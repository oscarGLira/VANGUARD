"""
BATFISH VERIFIER CLIENT - Connects to Batfish Flask API
API: http://192.168.56.110:5000
FULL CODE - No partial implementations
"""

import requests
import json
import time
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field

@dataclass
class BatfishError:
    """Represents a Batfish validation error"""
    line: int
    command: str
    error_type: str
    message: str
    suggestion: Optional[str] = None

@dataclass
class BatfishValidationResult:
    """Batfish validation result"""
    is_valid: bool
    errors: List[BatfishError]
    warnings: List[BatfishError]
    syntax_score: float
    semantic_score: float
    format_score: float
    overall_score: float
    details: Dict = field(default_factory=dict)

class BatfishVerifier:
    """
    Client for Batfish Flask API
    API Server: http://192.168.56.110:5000
    FULL IMPLEMENTATION
    """
    
    def __init__(self, host: str = "192.168.56.110", port: int = 5000):
        """Initialize Batfish verifier client"""
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
        self.initialized = False
        self.last_response = None
    
    def check_connection(self) -> bool:
        """Check the Batfish API using the verified /topology endpoint.

        The server used in this project returns HTTP 404 for /health, while
        /topology has been confirmed to return HTTP 200 with JSON. Therefore,
        /health must not be used as the liveness check here.
        """
        try:
            response = self.session.get(
                f"{self.base_url}/topology",
                timeout=10
            )
            response.raise_for_status()
            response.json()  # Ensure the endpoint returned valid JSON.
            print(f"   ✓ Batfish API is accessible at {self.base_url}")
            return True
        except requests.exceptions.ConnectionError:
            print(f"   ⚠ Cannot connect to Batfish API at {self.base_url}")
            return False
        except requests.exceptions.Timeout:
            print(f"   ⚠ Batfish API timeout at {self.base_url}")
            return False
        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else "unknown"
            print(f"   ⚠ Batfish API returned HTTP {status} from /topology")
            return False
        except (ValueError, requests.exceptions.RequestException) as e:
            print(f"   ⚠ Batfish API response error: {e}")
            return False
        except Exception as e:
            print(f"   ⚠ Batfish API error: {e}")
            return False
    
    def initialize(self) -> bool:
        """Initialize connection to Batfish API"""
        try:
            if not self.check_connection():
                print(f"   ⚠ Batfish API not accessible at {self.base_url}")
                print(f"   ℹ Make sure verifier.py is running on Batfish VM")
                print(f"   ℹ Run: python /home/user/MV_framework/snapshot/verifier.py")
                self.initialized = False
                return False
            
            self.initialized = True
            print(f"   ✓ Connected to Batfish API at {self.base_url}")
            return True
            
        except Exception as e:
            print(f"   ⚠ Batfish initialization failed: {e}")
            self.initialized = False
            return False
    
    def verify_syntax(self, device_name: str, commands: List[str]) -> Dict:
        """
        Check syntax using /syntax endpoint
        POST to http://192.168.56.110:5000/syntax
        """
        if not self.initialized:
            return {"result": "Error", "error": "Batfish not initialized"}
        
        try:
            payload = {
                "device_name": device_name,
                "llm_response": commands
            }
            
            response = self.session.post(
                f"{self.base_url}/syntax",
                json=payload,
                timeout=30
            )
            
            self.last_response = response
            
            if response.status_code == 200:
                return response.json()
            else:
                return {
                    "result": "Error",
                    "error": f"HTTP {response.status_code}: {response.text}"
                }
                
        except requests.exceptions.Timeout:
            return {"result": "Error", "error": "Timeout connecting to Batfish API"}
        except requests.exceptions.ConnectionError:
            return {"result": "Error", "error": "Cannot connect to Batfish API"}
        except Exception as e:
            return {"result": "Error", "error": str(e)}
    
    def verify_configuration(self, device_name: str, commands: List[str], 
                             verification_type: str = "DEFAULT", 
                             identifier: str = "DEFAULT") -> Dict:
        """
        Verify configuration using /verify endpoint
        POST to http://192.168.56.110:5000/verify
        
        verification_type options:
        - "DEFAULT": Basic verification
        - "FULL_VALIDATION": All Batfish questions
        - "SMART": Smart based on requirement
        - "VIABLE_ROUTES": Check viable routes
        - "FILTERED_ROUTES": Check filtered routes
        - "TRACEROUTE": Check traceroute
        
        identifier options:
        - For "DEFAULT": "CP", "TP", "L2", "BGP_SESSIONS", "BGP_ROUTES", 
          "OSPF_SESSIONS", "OSPF_ROUTES", "NODE_PROPERTIES", "REACHABILITY"
        - For "VIABLE_ROUTES": network (e.g., "10.0.0.0/24")
        - For "FILTERED_ROUTES": network (e.g., "10.0.0.0/24")
        - For "TRACEROUTE": "source->destination" (e.g., "10.0.0.1->10.0.0.2")
        """
        if not self.initialized:
            return {"result": "Error", "error": "Batfish not initialized"}
        
        try:
            payload = {
                "device_name": device_name,
                "llm_response": commands,
                "verification_type": verification_type,
                "identifier": identifier
            }
            
            response = self.session.post(
                f"{self.base_url}/verify",
                json=payload,
                timeout=60
            )
            
            self.last_response = response
            
            if response.status_code == 200:
                return response.json()
            else:
                return {
                    "result": "Error",
                    "error": f"HTTP {response.status_code}: {response.text}"
                }
                
        except requests.exceptions.Timeout:
            return {"result": "Error", "error": "Timeout connecting to Batfish API"}
        except requests.exceptions.ConnectionError:
            return {"result": "Error", "error": "Cannot connect to Batfish API"}
        except Exception as e:
            return {"result": "Error", "error": str(e)}
    
    def apply_config(self, device_name: str, commands: List[str]) -> Dict:
        """
        Apply configuration to snapshot using /llm_response endpoint
        POST to http://192.168.56.110:5000/llm_response
        """
        if not self.initialized:
            return {"result": "Error", "error": "Batfish not initialized"}
        
        try:
            payload = {
                "device_name": device_name,
                "llm_response": commands
            }
            
            response = self.session.post(
                f"{self.base_url}/llm_response",
                json=payload,
                timeout=30
            )
            
            self.last_response = response
            
            if response.status_code == 200:
                return response.json()
            else:
                return {
                    "result": "Error",
                    "error": f"HTTP {response.status_code}: {response.text}"
                }
                
        except requests.exceptions.Timeout:
            return {"result": "Error", "error": "Timeout connecting to Batfish API"}
        except requests.exceptions.ConnectionError:
            return {"result": "Error", "error": "Cannot connect to Batfish API"}
        except Exception as e:
            return {"result": "Error", "error": str(e)}
    
    def get_topology(self) -> Dict:
        """Get network topology from /topology endpoint"""
        try:
            response = self.session.get(f"{self.base_url}/topology", timeout=10)
            if response.status_code == 200:
                return response.json()
            else:
                return {"error": f"HTTP {response.status_code}"}
        except Exception as e:
            return {"error": str(e)}
    
    def get_devices(self) -> List[str]:
        """Get list of devices from snapshot"""
        try:
            response = self.session.get(f"{self.base_url}/devices", timeout=10)
            if response.status_code == 200:
                data = response.json()
                return data.get("devices", [])
            return []
        except Exception as e:
            return []
    
    def list_questions(self) -> Dict:
        """Get list of available Batfish questions"""
        try:
            response = self.session.get(f"{self.base_url}/questions", timeout=10)
            if response.status_code == 200:
                return response.json()
            return {}
        except Exception as e:
            return {"error": str(e)}
    
    def validate_config(self, config: str, device_name: str = "Router1") -> BatfishValidationResult:
        """
        Full validation of a Cisco IOS configuration using Batfish API
        Returns BatfishValidationResult with all metrics
        """
        # Extract commands from config
        _, commands = self._extract_commands(config)
        
        # If no commands, return error
        if not commands:
            return BatfishValidationResult(
                is_valid=False,
                errors=[BatfishError(0, "", "empty", "No commands found", "Generate valid commands")],
                warnings=[],
                syntax_score=0.0,
                semantic_score=0.0,
                format_score=0.0,
                overall_score=0.0,
                details={}
            )
        
        # Check format
        format_score = 1.0 if '~~~' in config else 0.5
        
        # Call /syntax endpoint
        syntax_result = self.verify_syntax(device_name, commands)
        
        errors = []
        warnings = []
        syntax_score = 1.0
        is_valid = False
        
        # Parse syntax result
        if syntax_result.get("result") == "Successful":
            is_valid = True
            syntax_score = 1.0
            
            # Check parse status
            parse_status = syntax_result.get("parse_status", [])
            for status in parse_status:
                if status.get("Status") != "PASSED":
                    is_valid = False
                    syntax_score = 0.5
                    errors.append(BatfishError(
                        line=0,
                        command="",
                        error_type="parse_error",
                        message=f"Parse error: {status.get('File', '')} - {status.get('Status', '')}",
                        suggestion="Check syntax"
                    ))
            
            # Check init issues
            init_issues = syntax_result.get("init_issues", [])
            for issue in init_issues:
                is_valid = False
                syntax_score = 0.7
                errors.append(BatfishError(
                    line=issue.get("Line", 0),
                    command=issue.get("Context", ""),
                    error_type="init_error",
                    message=issue.get("Message", "Unknown initialization issue"),
                    suggestion=issue.get("Suggestion", "")
                ))
                
        else:
            syntax_score = 0.3
            error_msg = syntax_result.get("error", "Syntax check failed")
            errors.append(BatfishError(
                line=0,
                command="",
                error_type="syntax_error",
                message=error_msg,
                suggestion="Fix syntax errors"
            ))
        
        # Check semantic errors (basic local checks)
        semantic_score = 1.0
        semantic_errors = self._check_semantic_errors(commands)
        if semantic_errors:
            semantic_score = 0.8
            errors.extend(semantic_errors)
        
        # Calculate overall score
        overall_score = (0.30 * syntax_score + 
                        0.20 * semantic_score + 
                        0.50 * format_score)
        
        # Determine final validity
        final_valid = is_valid and len(errors) == 0
        
        return BatfishValidationResult(
            is_valid=final_valid,
            errors=errors,
            warnings=warnings,
            syntax_score=syntax_score,
            semantic_score=semantic_score,
            format_score=format_score,
            overall_score=overall_score,
            details=syntax_result
        )
    
    def _extract_commands(self, config: str) -> Tuple[str, List[str]]:
        """Extract device name and commands from config"""
        if not config:
            return "Router", []
        
        device = "Router"
        commands = []
        in_config = False
        
        for line in config.split('\n'):
            line = line.strip()
            if not line:
                continue
            if line == '~~~':
                in_config = not in_config
                continue
            if not in_config and line and not line.startswith('~~~'):
                if not any(line.lower().startswith(kw) for kw in ['interface', 'ip', 'router', 'vlan', 'access-list']):
                    if not line.startswith('!') and not line.startswith('#'):
                        device = line
                        continue
            if in_config:
                commands.append(line)
        
        # If no commands extracted, try to find them
        if not commands:
            for line in config.split('\n'):
                line = line.strip()
                if line and not line.startswith('~~~'):
                    if any(line.lower().startswith(kw) for kw in ['interface', 'ip', 'router', 'vlan', 'access-list']):
                        commands.append(line)
        
        return device, commands
    
    def _check_semantic_errors(self, commands: List[str]) -> List[BatfishError]:
        """Check for common semantic errors in Cisco IOS config"""
        errors = []
        
        for i, cmd in enumerate(commands):
            cmd_lower = cmd.lower()
            
            # Check for CIDR in ip route
            if 'ip route' in cmd_lower and '/' in cmd:
                errors.append(BatfishError(
                    line=i,
                    command=cmd,
                    error_type='semantic_error',
                    message='CIDR notation not supported in ip route',
                    suggestion='Use dotted decimal mask (e.g., 255.255.255.0)'
                ))
            
            # Check for interface with no shutdown
            if 'interface' in cmd_lower:
                has_no_shutdown = False
                for j in range(i+1, min(i+5, len(commands))):
                    if 'no shutdown' in commands[j].lower():
                        has_no_shutdown = True
                        break
                if not has_no_shutdown:
                    interface = cmd.replace('interface', '').strip()
                    if not any(x in interface.lower() for x in ['vlan', 'loopback']):
                        errors.append(BatfishError(
                            line=i,
                            command=cmd,
                            error_type='semantic_error',
                            message=f'Interface {interface} has no "no shutdown"',
                            suggestion='Add "no shutdown"'
                        ))
        
        return errors


# Alias for compatibility
EnhancedBatfishVerifier = BatfishVerifier