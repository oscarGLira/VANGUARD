import os
import pandas as pd
import re
import ollama
from typing import Dict, List, Tuple
import time
import json

# ==================== CONFIGURATION ====================
INPUT_FILE = "generated_data.csv"
OUTPUT_FILE = "generated_data_improved2.csv"
METADATA_FILE = "configuration_metadata.json"

# Models to use
MODELS_TO_TRY = [
    ('llama3', 'llama3.2:3b'),
    ('zephyr', 'zephyr-finetuned:latest'),
    ('codegemma', 'codegemma:7b'),
]

# ==================== GOAL ENHANCEMENT ====================

class GoalEnhancer:
    """Extract and structure goals from requirements"""
    
    # Intent categories with keywords
    INTENT_KEYWORDS = {
        'static_route': ['static route', 'ip route', 'default gateway', 'default route'],
        'ospf': ['ospf', 'open shortest path first'],
        'bgp': ['bgp', 'border gateway protocol'],
        'eigrp': ['eigrp', 'enhanced interior gateway routing protocol'],
        'rip': ['rip', 'routing information protocol'],
        'vlan': ['vlan', 'virtual lan', 'switchport access vlan'],
        'trunk': ['trunk', 'dot1q', 'vlan tagging'],
        'etherchannel': ['etherchannel', 'port-channel', 'link aggregation'],
        'dhcp_snooping': ['dhcp snooping', 'dhcp guard'],
        'port_security': ['port security', 'mac address', 'switchport port-security'],
        'acl': ['access-list', 'acl', 'permit', 'deny', 'access list'],
        'nat': ['nat', 'network address translation', 'overload'],
        'qos': ['qos', 'quality of service', 'traffic shaping', 'policing'],
        'vpn': ['ipsec', 'vpn', 'crypto map', 'isakmp'],
        'snmp': ['snmp', 'simple network management protocol'],
        'syslog': ['syslog', 'logging host'],
        'ntp': ['ntp', 'network time protocol'],
        'aaa': ['aaa', 'authentication', 'authorization', 'accounting'],
        'vtp': ['vtp', 'vlan trunking protocol'],
        'stp': ['spanning-tree', 'stp', 'rapid-pvst'],
    }
    
    # Goal templates by category
    GOAL_TEMPLATES = {
        'static_route': {
            'category': 'routing',
            'complexity': 'low',
            'required_commands': ['ip route {network} {mask} {next-hop}'],
            'verification': ['show ip route {network}', 'ping {next-hop}']
        },
        'ospf': {
            'category': 'routing',
            'complexity': 'medium',
            'required_commands': ['router ospf {process}', 'network {network} {wildcard} area {area}'],
            'verification': ['show ip ospf neighbor', 'show ip route ospf']
        },
        'bgp': {
            'category': 'routing',
            'complexity': 'high',
            'required_commands': ['router bgp {asn}', 'neighbor {ip} remote-as {asn}'],
            'verification': ['show ip bgp summary', 'show ip bgp neighbors']
        },
        'vlan': {
            'category': 'switching',
            'complexity': 'low',
            'required_commands': ['vlan {id}', 'name {name}'],
            'verification': ['show vlan', 'show vlan id {id}']
        },
        'acl': {
            'category': 'security',
            'complexity': 'medium',
            'required_commands': ['access-list {number} {action} {protocol} {source} {dest}'],
            'verification': ['show access-lists', 'show ip access-list {number}']
        },
        'nat': {
            'category': 'security',
            'complexity': 'medium',
            'required_commands': ['ip nat inside source list {acl} interface {interface} overload'],
            'verification': ['show ip nat translations', 'show ip nat statistics']
        },
        'dhcp_snooping': {
            'category': 'security',
            'complexity': 'low',
            'required_commands': ['ip dhcp snooping', 'interface {interface}', ' ip dhcp snooping trust'],
            'verification': ['show ip dhcp snooping', 'show ip dhcp snooping binding']
        },
        'port_security': {
            'category': 'security',
            'complexity': 'low',
            'required_commands': ['switchport port-security', 'switchport port-security maximum {max}'],
            'verification': ['show port-security', 'show port-security interface {interface}']
        },
        'qos': {
            'category': 'quality_of_service',
            'complexity': 'high',
            'required_commands': ['class-map match-any {name}', 'policy-map {name}', 'service-policy {name}'],
            'verification': ['show policy-map', 'show policy-map interface {interface}']
        },
        'vpn': {
            'category': 'security',
            'complexity': 'high',
            'required_commands': ['crypto isakmp policy {priority}', 'crypto ipsec transform-set {name}'],
            'verification': ['show crypto isakmp sa', 'show crypto ipsec sa']
        }
    }
    
    @staticmethod
    def detect_intent(requirement: str) -> Tuple[str, float]:
        """Detect the primary intent of the requirement"""
        req_lower = requirement.lower()
        
        best_intent = 'general'
        best_score = 0
        
        for intent, keywords in GoalEnhancer.INTENT_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in req_lower)
            if score > best_score:
                best_score = score
                best_intent = intent
        
        # Default to general if no match
        if best_score == 0:
            best_intent = 'general'
            # Try to detect from context
            if 'configure' in req_lower:
                best_intent = 'general_config'
            elif 'set up' in req_lower or 'implement' in req_lower:
                best_intent = 'general_config'
        
        confidence = min(best_score / 3, 1.0)  # Normalize to 0-1
        return best_intent, confidence
    
    @staticmethod
    def extract_parameters(requirement: str, intent: str) -> Dict:
        """Extract parameters from requirement text"""
        params = {}
        req_lower = requirement.lower()
        
        # Extract IP addresses
        ip_pattern = r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'
        ips = re.findall(ip_pattern, requirement)
        if ips:
            params['ip_addresses'] = ips
        
        # Extract subnet masks or CIDR
        mask_pattern = r'/(\d{1,2})|(\d+\.\d+\.\d+\.\d+)'
        masks = re.findall(mask_pattern, requirement)
        if masks:
            params['masks'] = masks
        
        # Extract numbers (VLAN IDs, AS numbers, etc.)
        numbers = re.findall(r'\b(\d+)\b', requirement)
        if numbers:
            params['numbers'] = [int(n) for n in numbers if int(n) < 65536][:5]
        
        # Extract interface names
        interface_pattern = r'\b(?:[Gg]igabit[Ee]thernet|FastEthernet|Serial|Vlan)\d+(?:/\d+)*(?:\.\d+)?\b'
        interfaces = re.findall(interface_pattern, requirement)
        if interfaces:
            params['interfaces'] = interfaces
        
        # Extract protocol names
        protocol_pattern = r'\b(?:tcp|udp|icmp|http|https|ssh|telnet|ftp|snmp)\b'
        protocols = re.findall(protocol_pattern, requirement.lower())
        if protocols:
            params['protocols'] = list(set(protocols))
        
        # Extract action (permit/deny)
        if 'permit' in req_lower:
            params['action'] = 'permit'
        elif 'deny' in req_lower:
            params['action'] = 'deny'
        elif 'block' in req_lower:
            params['action'] = 'deny'
        elif 'allow' in req_lower:
            params['action'] = 'permit'
        
        return params
    
    @staticmethod
    def enhance_requirement(requirement: str) -> Dict:
        """Create enhanced goal metadata"""
        intent, confidence = GoalEnhancer.detect_intent(requirement)
        params = GoalEnhancer.extract_parameters(requirement, intent)
        
        # Get template if available
        template = GoalEnhancer.GOAL_TEMPLATES.get(intent, {
            'category': 'general',
            'complexity': 'unknown',
            'required_commands': [],
            'verification': []
        })
        
        enhanced = {
            'original_requirement': requirement,
            'cleaned_requirement': GoalEnhancer.clean_requirement(requirement),
            'intent': intent,
            'intent_confidence': confidence,
            'category': template['category'],
            'complexity': template['complexity'],
            'parameters': params,
            'required_commands': template['required_commands'],
            'verification_commands': template['verification']
        }
        
        return enhanced
    
    @staticmethod
    def clean_requirement(requirement: str) -> str:
        """Clean and standardize requirement text"""
        # Remove common prefixes
        prefixes = ['steps to ', 'how to ', 'configuration for ', 'implement ', 'set up ']
        cleaned = requirement.lower()
        for prefix in prefixes:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
        
        # Capitalize first letter
        cleaned = cleaned[0].upper() + cleaned[1:] if cleaned else ""
        
        # Ensure ends with period
        if not cleaned.endswith('.'):
            cleaned += '.'
        
        return cleaned

# ==================== SYNTAX IMPROVER ====================

class SyntaxImprover:
    """Improve command syntax based on device type"""
    
    # Device-specific command patterns
    DEVICE_PATTERNS = {
        'router': {
            'static_route': 'ip route {network} {mask} {next-hop}',
            'ospf': 'router ospf {process}\n network {network} {wildcard} area {area}',
            'bgp': 'router bgp {asn}\n neighbor {neighbor} remote-as {remote_as}',
            'interface': 'interface {name}\n ip address {ip} {mask}\n no shutdown'
        },
        'switch': {
            'vlan': 'vlan {id}\n name {name}',
            'trunk': 'interface {interface}\n switchport mode trunk\n switchport trunk allowed vlan {vlans}',
            'port_security': 'interface {interface}\n switchport port-security\n switchport port-security maximum {max}',
            'dhcp_snooping': 'ip dhcp snooping\ninterface {interface}\n ip dhcp snooping trust'
        },
        'firewall': {
            'static_route': 'route {interface} {network} {mask} {next-hop}',
            'nat': 'nat (inside,outside) source dynamic {interface} interface',
            'acl': 'access-list {name} extended {action} {protocol} {source} {dest}'
        }
    }
    
    # Command transformations
    COMMAND_FIXES = [
        (r'router static', 'ip route'),
        (r'quality of service', 'class-map'),
        (r'police rate', 'police'),
        (r'switchport trunk allowed vlan 1-4094', 'switchport trunk allowed vlan all'),
        (r'no logging console\s*\n\s*logging host', 'logging host'),
    ]
    
    @staticmethod
    def fix_command_syntax(command: str, device: str = 'router') -> str:
        """Fix individual command syntax"""
        fixed = command
        
        # Apply pattern fixes
        for pattern, replacement in SyntaxImprover.COMMAND_FIXES:
            fixed = re.sub(pattern, replacement, fixed, flags=re.IGNORECASE)
        
        # Fix interface naming
        if 'interface' in fixed.lower():
            # Standardize interface names
            fixed = re.sub(r'[Gg]igabit0', 'GigabitEthernet0', fixed)
            fixed = re.sub(r'[Ff]ast0', 'FastEthernet0', fixed)
        
        # Fix IP route mask (convert CIDR to subnet mask)
        if 'ip route' in fixed.lower():
            match = re.search(r'(\d+\.\d+\.\d+\.\d+)/(\d+)', fixed)
            if match:
                network, cidr = match.groups()
                mask = {
                    '8': '255.0.0.0', '16': '255.255.0.0', '24': '255.255.255.0',
                    '22': '255.255.252.0', '20': '255.255.240.0'
                }.get(cidr, f'255.255.255.{256 - 2**(32-int(cidr))}')
                fixed = re.sub(r'/\d+', f' {mask}', fixed)
        
        return fixed
    
    @staticmethod
    def validate_syntax(commands: List[str]) -> Tuple[bool, List[str]]:
        """Validate command syntax"""
        errors = []
        
        # Check each command
        for cmd in commands:
            cmd_lower = cmd.lower()
            
            # Check for common errors
            if 'router static' in cmd_lower:
                errors.append(f"Invalid command: '{cmd}' - Use 'ip route' instead")
            
            if 'quality of service' in cmd_lower:
                errors.append(f"Invalid command: '{cmd}' - Use proper QoS syntax")
            
            if 'ip tcp-' in cmd_lower and 'adjust-mss' not in cmd_lower:
                errors.append(f"Garbage command: '{cmd}' - Remove")
            
            # Check interface commands
            if cmd_lower.startswith('interface'):
                if 'no shutdown' not in ' '.join(commands):
                    errors.append("Missing 'no shutdown' on interface")
        
        return len(errors) == 0, errors

# ==================== ENHANCED DATABASE BUILDER ====================

class EnhancedDatabaseBuilder:
    """Build improved dataset with metadata"""
    
    def __init__(self):
        self.goal_enhancer = GoalEnhancer()
        self.syntax_improver = SyntaxImprover()
    
    def process_row(self, row: Dict, idx: int, total: int) -> Dict:
        """Process a single row with full enhancement"""
        
        requirement = row['requirement']
        config_str = row['configuration']
        
        print(f"\n[{idx+1}/{total}] Processing: {requirement[:60]}...")
        
        # Step 1: Enhance goal
        enhanced_goal = self.goal_enhancer.enhance_requirement(requirement)
        
        # Step 2: Clean configuration
        device, config_body = self.extract_device_config(config_str)
        cleaned_body, issues = self.clean_config(config_body)
        
        # Step 3: Fix syntax
        commands = cleaned_body.split('\n') if cleaned_body else []
        fixed_commands = [self.syntax_improver.fix_command_syntax(cmd, device.lower()) for cmd in commands if cmd.strip()]
        
        # Step 4: Validate
        is_valid, validation_errors = self.syntax_improver.validate_syntax(fixed_commands)
        
        # Step 5: Add missing required commands if needed
        if enhanced_goal['required_commands'] and not is_valid:
            fixed_commands = self.add_missing_commands(fixed_commands, enhanced_goal)
        
        # Rebuild config
        final_config = self.rebuild_config(device, fixed_commands)
        
        # Create enhanced row
        enhanced_row = {
            'requirement': enhanced_goal['cleaned_requirement'],
            'original_requirement': requirement,
            'goal_intent': enhanced_goal['intent'],
            'goal_category': enhanced_goal['category'],
            'goal_complexity': enhanced_goal['complexity'],
            'goal_confidence': enhanced_goal['intent_confidence'],
            'parameters': json.dumps(enhanced_goal['parameters']),
            'required_commands': '; '.join(enhanced_goal['required_commands']),
            'verification_commands': '; '.join(enhanced_goal['verification_commands']),
            'configuration': final_config,
            'device_type': device,
            'is_valid': is_valid,
            'validation_errors': '; '.join(validation_errors) if validation_errors else 'None',
            'syntax_fixes_applied': len(issues) if issues else 0
        }
        
        print(f"   ✓ Intent: {enhanced_goal['intent']} (confidence: {enhanced_goal['intent_confidence']:.2f})")
        print(f"   ✓ Valid: {is_valid}")
        
        return enhanced_row
    
    def extract_device_config(self, config_str: str) -> Tuple[str, str]:
        """Extract device and config body"""
        if not config_str or pd.isna(config_str):
            return "Router", ""
        
        match = re.search(r'([A-Za-z0-9_-]+)\s*\n~~~\s*\n(.*?)\n~~~', config_str, re.DOTALL)
        if match:
            return match.group(1).strip(), match.group(2).strip()
        
        return "Router", config_str.strip()
    
    def clean_config(self, config_body: str) -> Tuple[str, List[str]]:
        """Clean configuration"""
        if not config_body:
            return "", []
        
        issues = []
        lines = config_body.strip().split('\n')
        cleaned = []
        
        # Remove garbage lines
        garbage_patterns = [
            r'^!', r'^#', r'^end$', r'^exit$', r'^enable$',
            r'^line vty', r'^login$', r'^password',
            r'^ip tcp-', r'^buffer-policy', r'^policing',
            r'^class-based$', r'^policy-statement'
        ]
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Skip garbage
            skip = False
            for pattern in garbage_patterns:
                if re.match(pattern, line, re.IGNORECASE):
                    issues.append(f"Removed: {line[:30]}...")
                    skip = True
                    break
            if skip:
                continue
            
            cleaned.append(line)
        
        return '\n'.join(cleaned), issues
    
    def add_missing_commands(self, commands: List[str], enhanced_goal: Dict) -> List[str]:
        """Add missing required commands"""
        required = enhanced_goal.get('required_commands', [])
        if not required:
            return commands
        
        commands_lower = ' '.join(commands).lower()
        for req_cmd in required:
            # Extract base command for checking
            base_cmd = req_cmd.split()[0] if req_cmd else ""
            if base_cmd and base_cmd not in commands_lower:
                commands.insert(0, req_cmd.replace('{', '').replace('}', ''))
        
        return commands
    
    def rebuild_config(self, device: str, commands: List[str]) -> str:
        """Rebuild config in correct format"""
        if not commands:
            commands = ['! No configuration generated']
        
        # Remove duplicates
        seen = set()
        unique = []
        for cmd in commands:
            if cmd not in seen:
                seen.add(cmd)
                unique.append(cmd)
        
        return f"{device}\n~~~\n" + "\n".join(unique) + "\n~~~"

# ==================== MAIN PROCESSING ====================

def main():
    print("="*80)
    print("ENHANCED DATABASE BUILDER")
    print("Improving: Goal Accuracy | Syntax Accuracy | Format Accuracy")
    print("="*80)
    
    # Load dataset
    print(f"\n1. Loading {INPUT_FILE}...")
    
    if not os.path.exists(INPUT_FILE):
        print(f"   ❌ File '{INPUT_FILE}' not found!")
        return
    
    df = pd.read_csv(INPUT_FILE, encoding='utf-8')
    print(f"   Loaded {len(df)} rows")
    
    # Process each row
    builder = EnhancedDatabaseBuilder()
    enhanced_rows = []
    
    for idx, row in df.iterrows():
        try:
            enhanced_row = builder.process_row(row.to_dict(), idx, len(df))
            enhanced_rows.append(enhanced_row)
            time.sleep(0.3)  # Rate limiting
        except Exception as e:
            print(f"   ✗ Error: {e}")
            continue
    
    # Create enhanced dataframe
    enhanced_df = pd.DataFrame(enhanced_rows)
    
    # Save to CSV
    print(f"\n2. Saving enhanced dataset to {OUTPUT_FILE}...")
    enhanced_df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
    
    # Print statistics
    print("\n" + "="*80)
    print("DATABASE IMPROVEMENT STATISTICS")
    print("="*80)
    print(f"Total rows processed: {len(enhanced_rows)}")
    print(f"\nIntent distribution:")
    intent_counts = enhanced_df['goal_intent'].value_counts()
    for intent, count in intent_counts.items():
        print(f"  {intent}: {count} ({count/len(enhanced_rows)*100:.1f}%)")
    
    print(f"\nCategory distribution:")
    category_counts = enhanced_df['goal_category'].value_counts()
    for category, count in category_counts.items():
        print(f"  {category}: {count}")
    
    print(f"\nValid configurations: {enhanced_df['is_valid'].sum()}/{len(enhanced_rows)} ({enhanced_df['is_valid'].sum()/len(enhanced_rows)*100:.1f}%)")
    print(f"Average syntax fixes: {enhanced_df['syntax_fixes_applied'].mean():.1f}")
    
    print(f"\n✓ Output saved to: {OUTPUT_FILE}")
    print("\nNew columns added:")
    print("  - goal_intent, goal_category, goal_complexity, goal_confidence")
    print("  - parameters, required_commands, verification_commands")
    print("  - device_type, is_valid, validation_errors")
    
    # Show sample
    print("\n" + "="*80)
    print("SAMPLE ENHANCED ROW")
    print("="*80)
    sample = enhanced_df.iloc[0]
    print(f"Original: {sample['original_requirement']}")
    print(f"Cleaned: {sample['requirement']}")
    print(f"Intent: {sample['goal_intent']} (confidence: {sample['goal_confidence']})")
    print(f"Category: {sample['goal_category']}")
    print(f"Parameters: {sample['parameters']}")
    print(f"Required: {sample['required_commands']}")
    print(f"Valid: {sample['is_valid']}")

if __name__ == "__main__":
    main()