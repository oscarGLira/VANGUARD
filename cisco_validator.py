"""
CISCO IOS VALIDATOR - Deterministic validation and repair for Cisco configurations
"""

import re
import ipaddress
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field

@dataclass
class ValidationError:
    line: int
    command: str
    error_type: str
    message: str
    suggestion: Optional[str] = None

@dataclass
class ValidationResult:
    is_valid: bool
    errors: List[ValidationError]
    warnings: List[ValidationError]
    coverage_score: float
    semantic_score: float
    format_score: float
    syntax_score: float
    
    @property
    def overall_score(self) -> float:
        return (0.25 * self.format_score + 
                0.30 * self.syntax_score + 
                0.25 * self.coverage_score + 
                0.20 * self.semantic_score)

class CiscoSyntaxValidator:
    """Deterministic Cisco IOS syntax validator"""
    
    def __init__(self):
        self.command_patterns = {
            'interface': r'^interface\s+(\S+)',
            'ip_address': r'^ip\s+address\s+(\S+)\s+(\S+)',
            'ip_route': r'^ip\s+route\s+(\S+)\s+(\S+)\s+(\S+)',
            'access_list': r'^access-list\s+(\d+)\s+(permit|deny)\s+(\S+)\s+(\S+)\s+(\S+)(?:\s+eq\s+(\d+))?',
            'router_ospf': r'^router\s+ospf\s+(\d+)',
            'network_area': r'^network\s+(\S+)\s+(\S+)\s+area\s+(\d+)',
            'vlan': r'^vlan\s+(\d+)',
            'no_shutdown': r'^no\s+shutdown$',
            'description': r'^description\s+(.+)',
            'ip_acl': r'^ip\s+access-list\s+(extended|standard)\s+(\S+)',
            'permit_deny': r'^(permit|deny)\s+(\S+)\s+(\S+)\s+(\S+)(?:\s+eq\s+(\d+))?',
        }
        
        self.valid_interface_types = {
            'GigabitEthernet', 'FastEthernet', 'TenGigabitEthernet',
            'Serial', 'Vlan', 'Port-channel', 'Loopback', 'Tunnel',
            'Virtual-Template', 'Dialer', 'ATM', 'POS'
        }
        
        self.valid_protocols = {
            'tcp', 'udp', 'icmp', 'ospf', 'eigrp', 'bgp', 'rip',
            'gre', 'esp', 'ah', 'ip', 'ipv6', 'http', 'https'
        }
    
    def validate(self, commands: List[str]) -> ValidationResult:
        """Validate all commands in a configuration"""
        errors = []
        warnings = []
        format_score = 1.0
        syntax_score = 1.0
        
        if not commands:
            errors.append(ValidationError(
                line=0,
                command="",
                error_type="empty",
                message="No commands found in configuration",
                suggestion="Generate at least one valid command"
            ))
            return ValidationResult(False, errors, warnings, 0.0, 0.0, 0.0, 0.0)
        
        in_interface = False
        
        for i, cmd in enumerate(commands):
            cmd = cmd.strip()
            if not cmd:
                continue
                
            if self._has_router_prompt(cmd):
                errors.append(ValidationError(
                    line=i,
                    command=cmd,
                    error_type="prompt",
                    message="Command contains router prompt (# or >)",
                    suggestion="Remove router prompt"
                ))
                syntax_score = min(syntax_score, 0.5)
                continue
            
            if cmd.startswith('interface'):
                valid, error = self._validate_interface(cmd)
                if not valid and error:
                    errors.append(error)
                    syntax_score = min(syntax_score, 0.5)
                in_interface = True
            
            elif in_interface and cmd.startswith(' '):
                subcmd = cmd.strip()
                valid, error = self._validate_interface_subcommand(subcmd)
                if not valid and error:
                    errors.append(error)
                    syntax_score = min(syntax_score, 0.5)
            
            elif cmd.startswith('ip route'):
                valid, error = self._validate_ip_route(cmd)
                if not valid and error:
                    errors.append(error)
                    syntax_score = min(syntax_score, 0.5)
            
            elif cmd.startswith('access-list') or cmd.startswith('ip access-list'):
                valid, error = self._validate_acl(cmd)
                if not valid and error:
                    errors.append(error)
                    syntax_score = min(syntax_score, 0.5)
            
            elif cmd.startswith('router'):
                valid, error = self._validate_router_command(cmd)
                if not valid and error:
                    errors.append(error)
                    syntax_score = min(syntax_score, 0.5)
            
            elif cmd.startswith('vlan'):
                valid, error = self._validate_vlan(cmd)
                if not valid and error:
                    errors.append(error)
                    syntax_score = min(syntax_score, 0.5)
            
            elif cmd.startswith('no shutdown'):
                pass
            
            elif cmd.startswith('description'):
                pass
            
            elif cmd.startswith('ip address'):
                valid, error = self._validate_ip_address(cmd)
                if not valid and error:
                    errors.append(error)
                    syntax_score = min(syntax_score, 0.5)
            
            else:
                warnings.append(ValidationError(
                    line=i,
                    command=cmd,
                    error_type="unknown",
                    message=f"Unknown or unvalidated command pattern",
                    suggestion="Review this command manually"
                ))
                syntax_score = min(syntax_score, 0.8)
        
        format_score = 1.0 if not any('###' in cmd or '```' in cmd for cmd in commands) else 0.5
        coverage_score = self._calculate_coverage(commands)
        semantic_score = self._calculate_semantic_score(commands)
        is_valid = len(errors) == 0
        
        return ValidationResult(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            coverage_score=coverage_score,
            semantic_score=semantic_score,
            format_score=format_score,
            syntax_score=syntax_score
        )
    
    def repair(self, commands: List[str], errors: List[ValidationError]) -> List[str]:
        """Attempt to repair commands based on validation errors"""
        repaired = commands.copy()
        
        for error in errors:
            if error.line < len(repaired) and error.suggestion:
                repaired[error.line] = error.suggestion
            
            elif error.error_type == "cidr" and error.command:
                repaired = self._fix_cidr_route(repaired, error)
            
            elif error.error_type == "interface_abbr":
                repaired = self._expand_interface_abbr(repaired, error)
        
        return repaired
    
    def _has_router_prompt(self, cmd: str) -> bool:
        patterns = [r'[A-Za-z0-9_-]+[#>]', r'\(config[^)]*\)']
        return any(re.search(pattern, cmd) for pattern in patterns)
    
    def _validate_interface(self, cmd: str) -> Tuple[bool, Optional[ValidationError]]:
        match = re.match(self.command_patterns['interface'], cmd)
        if not match:
            return False, ValidationError(
                line=0, command=cmd, error_type="syntax",
                message="Invalid interface syntax",
                suggestion="Use: interface GigabitEthernet0/0"
            )
        
        interface_name = match.group(1)
        interface_type = re.sub(r'\d+.*$', '', interface_name)
        
        if interface_type not in self.valid_interface_types:
            expanded = self._expand_interface_abbreviation(interface_type)
            if expanded:
                return False, ValidationError(
                    line=0, command=cmd, error_type="interface_abbr",
                    message=f"Unknown interface type '{interface_type}'",
                    suggestion=f"interface {expanded}{interface_name[len(interface_type):]}"
                )
            
            return False, ValidationError(
                line=0, command=cmd, error_type="syntax",
                message=f"Invalid interface type '{interface_type}'",
                suggestion=f"Use one of: {', '.join(list(self.valid_interface_types)[:5])}..."
            )
        
        return True, None
    
    def _validate_ip_route(self, cmd: str) -> Tuple[bool, Optional[ValidationError]]:
        match = re.match(self.command_patterns['ip_route'], cmd)
        if not match:
            return False, ValidationError(
                line=0, command=cmd, error_type="syntax",
                message="Invalid ip route syntax",
                suggestion="ip route <network> <mask> <next-hop>"
            )
        
        network = match.group(1)
        mask = match.group(2)
        next_hop = match.group(3)
        
        if '/' in network:
            return False, ValidationError(
                line=0, command=cmd, error_type="cidr",
                message="CIDR notation not supported in IOS ip route",
                suggestion=f"ip route {network.replace('/', ' ')} {next_hop}"
            )
        
        try:
            ipaddress.IPv4Address(network)
            ipaddress.IPv4Address(next_hop)
        except ValueError:
            return False, ValidationError(
                line=0, command=cmd, error_type="ip",
                message="Invalid IP address format",
                suggestion="Use valid IPv4 addresses"
            )
        
        try:
            ipaddress.IPv4Address(mask)
        except ValueError:
            return False, ValidationError(
                line=0, command=cmd, error_type="mask",
                message="Invalid netmask format",
                suggestion="Use dotted decimal mask (255.255.255.0)"
            )
        
        return True, None
    
    def _validate_acl(self, cmd: str) -> Tuple[bool, Optional[ValidationError]]:
        cmd_lower = cmd.lower()
        
        if cmd_lower.startswith('ip access-list'):
            match = re.match(r'ip\s+access-list\s+(extended|standard)\s+(\S+)', cmd_lower)
            if not match:
                return False, ValidationError(
                    line=0, command=cmd, error_type="syntax",
                    message="Invalid named ACL syntax",
                    suggestion="ip access-list extended NAME"
                )
            return True, None
        
        elif cmd_lower.startswith('access-list'):
            match = re.match(self.command_patterns['access_list'], cmd_lower)
            if not match:
                if re.match(r'access-list\s+\d+\s+(permit|deny)', cmd_lower):
                    return True, None
                return False, ValidationError(
                    line=0, command=cmd, error_type="syntax",
                    message="Invalid ACL syntax",
                    suggestion="access-list 100 permit ip any any"
                )
            
            protocol = match.group(3).lower()
            if protocol not in self.valid_protocols:
                return False, ValidationError(
                    line=0, command=cmd, error_type="protocol",
                    message=f"Unknown protocol '{protocol}'",
                    suggestion=f"Use one of: {', '.join(list(self.valid_protocols)[:5])}..."
                )
            return True, None
        
        return False, ValidationError(
            line=0, command=cmd, error_type="syntax",
            message="Invalid ACL syntax",
            suggestion="access-list <num> <permit|deny> <protocol> <source> <dest>"
        )
    
    def _validate_router_command(self, cmd: str) -> Tuple[bool, Optional[ValidationError]]:
        cmd_lower = cmd.lower()
        if cmd_lower.startswith('router ospf'):
            match = re.match(r'router\s+ospf\s+(\d+)', cmd_lower)
            if not match:
                return False, ValidationError(
                    line=0, command=cmd, error_type="syntax",
                    message="Invalid OSPF syntax",
                    suggestion="router ospf <process-id>"
                )
            return True, None
        
        elif cmd_lower.startswith('router bgp'):
            match = re.match(r'router\s+bgp\s+(\d+)', cmd_lower)
            if not match:
                return False, ValidationError(
                    line=0, command=cmd, error_type="syntax",
                    message="Invalid BGP syntax",
                    suggestion="router bgp <as-number>"
                )
            return True, None
        
        return False, ValidationError(
            line=0, command=cmd, error_type="syntax",
            message="Unknown routing protocol",
            suggestion="Use: router ospf <pid> or router bgp <asn>"
        )
    
    def _validate_vlan(self, cmd: str) -> Tuple[bool, Optional[ValidationError]]:
        match = re.match(self.command_patterns['vlan'], cmd)
        if not match:
            return False, ValidationError(
                line=0, command=cmd, error_type="syntax",
                message="Invalid VLAN syntax",
                suggestion="vlan <vlan-id>"
            )
        
        vlan_id = int(match.group(1))
        if vlan_id < 1 or vlan_id > 4094:
            return False, ValidationError(
                line=0, command=cmd, error_type="value",
                message=f"Invalid VLAN ID {vlan_id}",
                suggestion="Use VLAN ID between 1 and 4094"
            )
        return True, None
    
    def _validate_ip_address(self, cmd: str) -> Tuple[bool, Optional[ValidationError]]:
        match = re.match(self.command_patterns['ip_address'], cmd)
        if not match:
            return False, ValidationError(
                line=0, command=cmd, error_type="syntax",
                message="Invalid ip address syntax",
                suggestion="ip address <ip> <mask>"
            )
        
        try:
            ipaddress.IPv4Address(match.group(1))
            ipaddress.IPv4Address(match.group(2))
        except ValueError:
            return False, ValidationError(
                line=0, command=cmd, error_type="ip",
                message="Invalid IP address format",
                suggestion="Use valid IPv4 addresses"
            )
        return True, None
    
    def _validate_interface_subcommand(self, cmd: str) -> Tuple[bool, Optional[ValidationError]]:
        valid_subcommands = {
            'ip address', 'no shutdown', 'shutdown', 'description',
            'interface', 'switchport', 'vlan', 'speed', 'duplex',
            'ip helper-address', 'ip access-group', 'standby',
            'ip ospf', 'ip pim', 'ip igmp'
        }
        
        cmd_lower = cmd.lower()
        for valid in valid_subcommands:
            if cmd_lower.startswith(valid):
                return True, None
        
        return False, ValidationError(
            line=0, command=cmd, error_type="syntax",
            message=f"Unknown interface subcommand",
            suggestion="Valid: ip address, no shutdown, description, switchport, etc."
        )
    
    def _expand_interface_abbreviation(self, abbr: str) -> Optional[str]:
        expansions = {
            'fa': 'FastEthernet', 'gi': 'GigabitEthernet',
            'te': 'TenGigabitEthernet', 'se': 'Serial',
            'vl': 'Vlan', 'po': 'Port-channel',
            'lo': 'Loopback', 'tu': 'Tunnel'
        }
        return expansions.get(abbr.lower())
    
    def _expand_interface_abbr(self, commands: List[str], error: ValidationError) -> List[str]:
        if error.line < len(commands):
            cmd = commands[error.line]
            for abbr, full in {
                'fa': 'FastEthernet', 'gi': 'GigabitEthernet',
                'te': 'TenGigabitEthernet', 'se': 'Serial',
                'vl': 'Vlan', 'po': 'Port-channel'
            }.items():
                pattern = rf'\b{abbr}(\d+)'
                if re.search(pattern, cmd):
                    commands[error.line] = re.sub(pattern, rf'{full}\1', cmd)
                    break
        return commands
    
    def _fix_cidr_route(self, commands: List[str], error: ValidationError) -> List[str]:
        if error.line < len(commands):
            cmd = commands[error.line]
            match = re.match(r'ip\s+route\s+(\S+)/(\d+)\s+(\S+)', cmd)
            if match:
                network, cidr, next_hop = match.groups()
                try:
                    mask = str(ipaddress.IPv4Network(f"0.0.0.0/{cidr}").netmask)
                    commands[error.line] = f"ip route {network} {mask} {next_hop}"
                except:
                    pass
        return commands
    
    def _calculate_coverage(self, commands: List[str]) -> float:
        if not commands:
            return 0.0
        
        essential_commands = {
            'interface': r'^interface',
            'ip_address': r'^ip\s+address',
            'no_shutdown': r'^no\s+shutdown$'
        }
        
        found = 0
        for pattern in essential_commands.values():
            if any(re.search(pattern, cmd, re.IGNORECASE) for cmd in commands):
                found += 1
        
        return found / len(essential_commands)
    
    def _calculate_semantic_score(self, commands: List[str]) -> float:
        if not commands:
            return 0.0
        
        score = 1.0
        has_interface = any(cmd.startswith('interface') for cmd in commands)
        has_ip = any('ip address' in cmd for cmd in commands)
        
        if has_interface and not has_ip:
            score *= 0.9
        
        acls = [cmd for cmd in commands if 'access-list' in cmd.lower()]
        if acls:
            for acl in acls:
                if 'permit' in acl and 'any' in acl:
                    score *= 0.95
        
        return min(1.0, max(0.0, score))


class RequirementCoverageValidator:
    """Validate that configuration satisfies all requirements"""
    
    def __init__(self):
        self.requirement_patterns = {
            'interface': r'interface|port|eth',
            'ip_address': r'ip|address|network|10\.|192\.|172\.',
            'routing': r'route|ospf|bgp|eigrp|static',
            'security': r'access-list|acl|permit|deny|firewall',
            'vlan': r'vlan|trunk|access'
        }
    
    def validate(self, requirement: str, commands: List[str]) -> Tuple[float, List[str]]:
        requirement_lower = requirement.lower()
        covered = []
        missing = []
        
        for req_type, pattern in self.requirement_patterns.items():
            if re.search(pattern, requirement_lower):
                if any(re.search(pattern, cmd.lower()) for cmd in commands):
                    covered.append(req_type)
                else:
                    missing.append(req_type)
        
        total = len(covered) + len(missing)
        coverage = len(covered) / total if total > 0 else 1.0
        
        return coverage, missing