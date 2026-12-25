import os
import pandas as pd
import re
import ollama
from typing import Dict, List, Tuple
import time

# ==================== CONFIGURATION ====================
INPUT_FILE = "generated_data.csv"
OUTPUT_FILE = "generated_data_improved.csv"

# Models to use (in order of preference)
MODELS_TO_TRY = [
    ('llama3', 'llama3.2:3b'),
    ('zephyr', 'zephyr-finetuned:latest'),
    ('codegemma', 'codegemma:7b'),
]

# ==================== ENHANCED CONFIG CLEANER ====================

class EnhancedConfigCleaner:
    """Improved cleaning with pattern recognition"""
    
    @staticmethod
    def cidr_to_mask(cidr: str) -> str:
        """Convert CIDR to subnet mask"""
        masks = {
            '8': '255.0.0.0', '16': '255.255.0.0', '24': '255.255.255.0',
            '22': '255.255.252.0', '20': '255.255.240.0', '28': '255.255.255.240',
            '30': '255.255.255.252', '32': '255.255.255.255'
        }
        return masks.get(cidr, '255.255.255.0')
    
    @staticmethod
    def clean_config(config_text: str) -> Tuple[str, List[str]]:
        """Clean configuration and return issues found"""
        if not config_text or pd.isna(config_text):
            return "", []
        
        issues = []
        lines = config_text.strip().split('\n')
        cleaned_lines = []
        in_interface = False
        interface_has_no_shutdown = False
        
        # Patterns to completely remove lines
        remove_patterns = [
            r'^!', r'^#', r'^end$', r'^exit$', r'^enable$',
            r'^configure terminal', r'^line vty', r'^login$',
            r'^password', r'^enable password', r'^crypto key generate',
            r'^ip domain-name', r'^ip ssh', r'^class-based$',
            r'^policy-statement', r'^queue-limit', r'^shape-queue',
            r'^voice-class', r'^ip tcp-', r'^buffer-policy',
            r'^policing', r'^weighted-fair-queue',
        ]
        
        for line in lines:
            line = line.strip()
            
            if not line:
                continue
            
            # Check for issues
            if 'router static' in line.lower():
                issues.append("Fixed 'router static' to 'ip route'")
                line = re.sub(r'router static', 'ip route', line, flags=re.IGNORECASE)
            
            if 'quality of service' in line.lower():
                issues.append("Fixed 'quality of service' syntax")
                if 'voice' in line.lower():
                    line = 'class-map match-any VOICE'
                elif 'video' in line.lower():
                    line = 'class-map match-any VIDEO'
                else:
                    continue
            
            # Remove forbidden lines
            skip = False
            for pattern in remove_patterns:
                if re.match(pattern, line, re.IGNORECASE):
                    skip = True
                    break
            if skip:
                continue
            
            # Fix static routes with CIDR
            if 'ip route' in line.lower():
                match = re.search(r'ip route\s+(\d+\.\d+\.\d+\.\d+)/(\d+)', line, re.IGNORECASE)
                if match:
                    network, cidr = match.groups()
                    mask = EnhancedConfigCleaner.cidr_to_mask(cidr)
                    line = re.sub(r'/\d+', f' {mask}', line, flags=re.IGNORECASE)
            
            # Track interface state
            if line.lower().startswith('interface'):
                if in_interface and not interface_has_no_shutdown:
                    cleaned_lines.append(' no shutdown')
                in_interface = True
                interface_has_no_shutdown = False
                cleaned_lines.append(line)
            elif in_interface and line.lower() == 'no shutdown':
                interface_has_no_shutdown = True
                cleaned_lines.append(line)
            else:
                cleaned_lines.append(line)
        
        # Add missing no shutdown to last interface
        if in_interface and not interface_has_no_shutdown:
            cleaned_lines.append(' no shutdown')
        
        # Remove duplicates
        seen = set()
        unique_lines = []
        for line in cleaned_lines:
            line_key = line.lower().strip()
            if line_key and line_key not in seen:
                seen.add(line_key)
                unique_lines.append(line)
        
        return '\n'.join(unique_lines), issues

# ==================== MULTI-MODEL CONFIG FIXER ====================

class MultiModelConfigFixer:
    """Use multiple models and pick best result"""
    
    def fix_with_model(self, model_name: str, model_key: str, config: str, requirement: str, device: str) -> Dict:
        """Fix config using a specific model"""
        
        prompt = f"""You are a Cisco IOS expert. Fix this configuration to be 100% correct.

REQUIREMENT: {requirement}
DEVICE: {device}

CURRENT CONFIG (HAS ERRORS):
{config}

STRICT RULES:
1. Use ONLY valid Cisco IOS commands
2. NO 'router static' - use 'ip route' with proper mask
3. NO 'quality of service' - use class-map/policy-map
4. NO garbage like 'ip tcp-*' or 'buffer-policy'
5. Add 'no shutdown' to ALL interfaces
6. Remove 'end', 'exit', 'enable', 'configure terminal'
7. Keep exact format with device name and ~~~

OUTPUT EXACT FORMAT:
{device}
~~~
<commands here, one per line>
~~~

Corrected configuration:"""
        
        try:
            start_time = time.time()
            response = ollama.chat(
                model=model_name,
                messages=[{'role': 'user', 'content': prompt}],
                options={
                    'temperature': 0.1,
                    'num_predict': 2048,
                    'repeat_penalty': 1.1
                }
            )
            elapsed = time.time() - start_time
            
            corrected = response['message']['content'].strip()
            
            return {
                'model': model_key,
                'model_name': model_name,
                'config': corrected,
                'time': elapsed,
                'success': True
            }
        except Exception as e:
            return {
                'model': model_key,
                'model_name': model_name,
                'config': config,
                'time': 0,
                'success': False,
                'error': str(e)
            }
    
    def fix_config(self, config: str, requirement: str, device: str) -> Tuple[str, Dict]:
        """Try multiple models and pick best result"""
        
        results = []
        
        # Try each model
        for model_key, model_name in MODELS_TO_TRY:
            print(f"   Trying {model_key} ({model_name})...")
            result = self.fix_with_model(model_name, model_key, config, requirement, device)
            results.append(result)
            
            if result['success']:
                print(f"     ✓ Completed in {result['time']:.1f}s")
            else:
                print(f"     ✗ Failed: {result.get('error', 'Unknown error')}")
            
            time.sleep(0.5)  # Small delay between models
        
        # Select best result (prefer successful, then fastest)
        successful = [r for r in results if r['success']]
        if successful:
            best = min(successful, key=lambda x: x['time'])
            print(f"\n   ✓ Selected {best['model']} (fastest: {best['time']:.1f}s)")
            return best['config'], best
        
        # All failed, return original
        print("\n   ✗ All models failed, keeping original")
        return config, results[0]
    
    @staticmethod
    def needs_fix(config: str) -> bool:
        """Determine if config needs fixing"""
        indicators = [
            'router static', 'quality of service', 'ip tcp-',
            'class-based', 'policy-statement', 'buffer-policy',
            'policing rate', 'ip tcp-fast-open'
        ]
        config_lower = config.lower()
        return any(indicator in config_lower for indicator in indicators)

# ==================== MAIN PROCESSING ====================

def extract_device_and_config(config_str: str) -> Tuple[str, str]:
    """Extract device name and config body"""
    if not config_str or pd.isna(config_str):
        return "Router", ""
    
    # Pattern: DeviceName\n~~~\nconfig\n~~~
    match = re.search(r'([A-Za-z0-9_-]+)\s*\n~~~\s*\n(.*?)\n~~~', config_str, re.DOTALL)
    if match:
        device = match.group(1).strip()
        config_body = match.group(2).strip()
        return device, config_body
    
    # Try without device
    match = re.search(r'~~~\s*\n(.*?)\n~~~', config_str, re.DOTALL)
    if match:
        return "Router", match.group(1).strip()
    
    return "Router", config_str.strip()

def rebuild_config(device: str, config_body: str) -> str:
    """Rebuild in proper format"""
    return f"{device}\n~~~\n{config_body}\n~~~"

def process_dataset():
    """Main function to clean dataset using multiple models"""
    
    print("="*80)
    print("MULTI-MODEL DATABASE CLEANER")
    print("="*80)
    
    print(f"\nUsing models: {[m[1] for m in MODELS_TO_TRY]}")
    
    # Initialize fixer
    fixer = MultiModelConfigFixer()
    
    # Load dataset
    print(f"\n1. Loading {INPUT_FILE}...")
    
    # Check if file exists
    if not os.path.exists(INPUT_FILE):
        print(f"   ❌ File '{INPUT_FILE}' not found!")
        print(f"   Current directory: {os.getcwd()}")
        print(f"   Files found: {os.listdir('.')}")
        return None
    
    df = pd.read_csv(INPUT_FILE, encoding='utf-8')
    print(f"   Loaded {len(df)} rows")
    
    # Statistics
    stats = {
        'total': len(df),
        'fixed_by_rules': 0,
        'fixed_by_models': 0,
        'already_clean': 0,
        'errors': 0,
        'model_usage': {}
    }
    
    # Process all rows
    improved_rows = []
    
    for idx, row in df.iterrows():
        print(f"\n[{idx+1}/{len(df)}] {row['requirement'][:60]}...")
        
        try:
            # Extract current config
            config_str = row['configuration']
            device, config_body = extract_device_and_config(config_str)
            
            # Step 1: Rule-based cleaning
            cleaned_body, issues = EnhancedConfigCleaner.clean_config(config_body)
            
            if issues:
                print(f"   → Rule fixes applied: {len(issues)} issues")
                stats['fixed_by_rules'] += 1
            
            # Step 2: Model-based fixing if needed
            if MultiModelConfigFixer.needs_fix(cleaned_body):
                print("   → Complex issues detected, using multiple models...")
                final_body, model_result = fixer.fix_config(cleaned_body, row['requirement'], device)
                
                # Track model usage
                model_used = model_result.get('model', 'unknown')
                stats['model_usage'][model_used] = stats['model_usage'].get(model_used, 0) + 1
                stats['fixed_by_models'] += 1
            else:
                final_body = cleaned_body
                if not issues:
                    stats['already_clean'] += 1
            
            # Step 3: Final cleanup pass
            final_body, _ = EnhancedConfigCleaner.clean_config(final_body)
            
            # Rebuild config
            final_config = rebuild_config(device, final_body)
            
            # Create improved row
            improved_row = row.copy()
            improved_row['configuration'] = final_config
            improved_rows.append(improved_row)
            
            print(f"   ✓ Final config ready ({len(final_body.split(chr(10)))} commands)")
            
        except Exception as e:
            print(f"   ✗ Error: {e}")
            stats['errors'] += 1
            improved_rows.append(row)
        
        # Rate limiting
        time.sleep(0.5)
    
    # Save results
    print(f"\n2. Saving to {OUTPUT_FILE}...")
    improved_df = pd.DataFrame(improved_rows)
    improved_df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
    
    # Print statistics
    print("\n" + "="*80)
    print("CLEANING STATISTICS")
    print("="*80)
    print(f"Total rows: {stats['total']}")
    print(f"Fixed by rules: {stats['fixed_by_rules']}")
    print(f"Fixed by AI models: {stats['fixed_by_models']}")
    print(f"Already clean: {stats['already_clean']}")
    print(f"Errors: {stats['errors']}")
    
    if stats['model_usage']:
        print("\nModel usage:")
        for model, count in stats['model_usage'].items():
            print(f"  {model}: {count} fixes")
    
    print(f"\n✓ Output saved to: {OUTPUT_FILE}")
    
    return improved_df

# ==================== RUN ====================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("STARTING DATABASE IMPROVEMENT")
    print("="*80)
    
    # Show models
    print("\nModels that will be used:")
    for key, name in MODELS_TO_TRY:
        print(f"  - {key} ({name})")
    print("="*80)
    
    # Run the improvement
    result = process_dataset()
    
    if result is not None:
        print("\n✅ Database improvement complete!")
        print(f"Use '{OUTPUT_FILE}' as your new RAG dataset")