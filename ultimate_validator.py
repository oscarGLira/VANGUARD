"""
ULTIMATE VALIDATION ENGINE - Combines all validators in parallel
FULL CODE - No partial implementations
"""

import time
import concurrent.futures
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field

from cisco_validator import CiscoSyntaxValidator, RequirementCoverageValidator
from batfish_verifier import BatfishVerifier, BatfishValidationResult, BatfishError

@dataclass
class ValidationScore:
    """Complete validation score from all validators"""
    syntax_score: float
    format_score: float
    semantic_score: float
    coverage_score: float
    overall_score: float
    is_valid: bool
    errors: List[Dict]
    warnings: List[Dict]
    batfish_valid: bool
    local_valid: bool
    coverage_valid: bool
    time: float
    details: Dict

class UltimateValidator:
    """
    Unified validation engine - runs all validators in parallel
    Combines: Cisco Syntax Validator + Batfish API + Requirement Coverage
    """
    
    def __init__(self, batfish_host: str = "192.168.56.110", batfish_port: int = 5000):
        """Initialize all validators"""
        self.local_validator = CiscoSyntaxValidator()
        self.coverage_validator = RequirementCoverageValidator()
        self.batfish_verifier = BatfishVerifier(host=batfish_host, port=batfish_port)
        self.batfish_initialized = False
        self.stats = {
            'total_validations': 0, 
            'batfish_success': 0, 
            'local_success': 0, 
            'average_time': 0,
            'batfish_failures': 0,
            'local_failures': 0
        }
    
    def initialize(self) -> bool:
        """Initialize connection to Batfish API"""
        self.batfish_initialized = self.batfish_verifier.initialize()
        return self.batfish_initialized
    
    def validate(self, config: str, requirement: str, device_name: str = "Router1") -> ValidationScore:
        """
        Run all validators in parallel for maximum speed
        Returns complete ValidationScore with all metrics
        """
        start_time = time.time()
        
        # Extract commands from config
        _, commands = self._extract_commands(config)
        
        # If no commands found, return error
        if not commands:
            return ValidationScore(
                syntax_score=0.0,
                format_score=0.0,
                semantic_score=0.0,
                coverage_score=0.0,
                overall_score=0.0,
                is_valid=False,
                errors=[{"type": "empty", "message": "No commands found in configuration"}],
                warnings=[],
                batfish_valid=False,
                local_valid=False,
                coverage_valid=False,
                time=0.0,
                details={}
            )
        
        # Run validators in parallel using ThreadPoolExecutor
        local_result = None
        coverage_result = None
        batfish_result = None
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            # Submit all validation tasks
            future_local = executor.submit(self._validate_local, commands)
            future_coverage = executor.submit(self._validate_coverage, requirement, commands)
            future_batfish = executor.submit(self._validate_batfish, config, device_name)
            
            # Collect results with timeouts
            try:
                local_result = future_local.result(timeout=10)
            except concurrent.futures.TimeoutError:
                print("   ⚠ Local validator timeout")
            except Exception as e:
                print(f"   ⚠ Local validator error: {e}")
            
            try:
                coverage_result = future_coverage.result(timeout=10)
            except concurrent.futures.TimeoutError:
                print("   ⚠ Coverage validator timeout")
            except Exception as e:
                print(f"   ⚠ Coverage validator error: {e}")
            
            try:
                batfish_result = future_batfish.result(timeout=30)
            except concurrent.futures.TimeoutError:
                print("   ⚠ Batfish validator timeout")
            except Exception as e:
                print(f"   ⚠ Batfish validator error: {e}")
        
        # Extract scores from local validator
        if local_result:
            syntax_score = local_result.syntax_score
            format_score = local_result.format_score
            semantic_score = local_result.semantic_score
            local_valid = local_result.is_valid
            local_errors = local_result.errors
        else:
            syntax_score = 0.0
            format_score = 0.0
            semantic_score = 0.0
            local_valid = False
            local_errors = []
        
        # Extract coverage score
        if coverage_result:
            coverage_score = coverage_result[0]
            missing_requirements = coverage_result[1]
        else:
            coverage_score = 0.0
            missing_requirements = []
        
        # Extract Batfish results
        if batfish_result:
            batfish_valid = batfish_result.is_valid
            batfish_errors = batfish_result.errors
            # Batfish can improve syntax and semantic scores
            syntax_score = max(syntax_score, batfish_result.syntax_score)
            semantic_score = max(semantic_score, batfish_result.semantic_score)
            self.stats['batfish_success'] += 1
        else:
            batfish_valid = False
            batfish_errors = []
            self.stats['batfish_failures'] += 1
        
        # Determine coverage validity (>= 80% is good)
        coverage_valid = coverage_score >= 0.80
        
        # Calculate overall score (weighted average)
        overall_score = (
            0.30 * syntax_score + 
            0.25 * format_score + 
            0.20 * semantic_score + 
            0.25 * coverage_score
        )
        
        # Determine if configuration is valid (overall >= 80% and at least one validator passes)
        is_valid = (
            overall_score >= 0.80 and 
            (local_valid or batfish_valid) and 
            coverage_valid
        )
        
        # Combine all errors
        all_errors = []
        
        # Add local validator errors
        for err in local_errors:
            all_errors.append({
                'type': 'local',
                'line': err.line,
                'command': err.command,
                'message': err.message,
                'suggestion': err.suggestion
            })
        
        # Add Batfish errors
        for err in batfish_errors:
            all_errors.append({
                'type': 'batfish',
                'line': err.line,
                'command': err.command,
                'message': err.message,
                'suggestion': err.suggestion
            })
        
        # Add coverage errors
        if missing_requirements:
            for req in missing_requirements[:5]:
                all_errors.append({
                    'type': 'coverage',
                    'line': 0,
                    'command': '',
                    'message': f"Missing requirement: {req}",
                    'suggestion': f"Add configuration for {req}"
                })
        
        # Update statistics
        self.stats['total_validations'] += 1
        if local_valid:
            self.stats['local_success'] += 1
        else:
            self.stats['local_failures'] += 1
        
        # Update average time
        elapsed_time = time.time() - start_time
        self.stats['average_time'] = (
            (self.stats['average_time'] * (self.stats['total_validations'] - 1) + 
             elapsed_time) / self.stats['total_validations']
        )
        
        # Return complete ValidationScore
        return ValidationScore(
            syntax_score=syntax_score,
            format_score=format_score,
            semantic_score=semantic_score,
            coverage_score=coverage_score,
            overall_score=overall_score,
            is_valid=is_valid,
            errors=all_errors,
            warnings=[],
            batfish_valid=batfish_valid,
            local_valid=local_valid,
            coverage_valid=coverage_valid,
            time=elapsed_time,
            details={
                'local': local_result,
                'coverage': coverage_result,
                'batfish': batfish_result,
                'commands_count': len(commands)
            }
        )
    
    def _validate_local(self, commands: List[str]) -> Any:
        """Run local Cisco syntax validator"""
        return self.local_validator.validate(commands)
    
    def _validate_coverage(self, requirement: str, commands: List[str]) -> Tuple[float, List[str]]:
        """Run requirement coverage validator"""
        return self.coverage_validator.validate(requirement, commands)
    
    def _validate_batfish(self, config: str, device_name: str) -> Optional[BatfishValidationResult]:
        """Run Batfish API validation with error handling"""
        if not self.batfish_initialized:
            return None
        
        try:
            result = self.batfish_verifier.validate_config(config, device_name)
            return result
        except Exception as e:
            # Return a validation result with the error
            return BatfishValidationResult(
                is_valid=False,
                errors=[BatfishError(
                    line=0,
                    command="",
                    error_type="batfish_error",
                    message=f"Batfish validation error: {str(e)}",
                    suggestion="Check Batfish connection and try again"
                )],
                warnings=[],
                syntax_score=0.5,
                semantic_score=0.5,
                format_score=0.5,
                overall_score=0.5,
                details={"error": str(e)}
            )
    
    def _extract_commands(self, config: str) -> Tuple[str, List[str]]:
        """Extract device name and commands from configuration"""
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
        
        # If no commands extracted, try to find them directly
        if not commands:
            for line in config.split('\n'):
                line = line.strip()
                if line and not line.startswith('~~~'):
                    if any(line.lower().startswith(kw) for kw in ['interface', 'ip', 'router', 'vlan', 'access-list']):
                        commands.append(line)
        
        return device, commands
    
    def get_stats(self) -> Dict:
        """Get validation statistics"""
        return {
            'total_validations': self.stats['total_validations'],
            'batfish_success': self.stats['batfish_success'],
            'batfish_failures': self.stats['batfish_failures'],
            'local_success': self.stats['local_success'],
            'local_failures': self.stats['local_failures'],
            'average_time': self.stats['average_time']
        }
    
    def reset_stats(self):
        """Reset all statistics"""
        self.stats = {
            'total_validations': 0,
            'batfish_success': 0,
            'local_success': 0,
            'average_time': 0,
            'batfish_failures': 0,
            'local_failures': 0
        }