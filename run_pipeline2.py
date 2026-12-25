"""
ENHANCED PIPELINE V5 - WITH YOUR BATFISH API INTEGRATION
Requirement → Classifier → Decomposer → Generator → Batfish API → Repair Loop
Batfish API: http://192.168.56.110:5000
"""

import os
import sys
import time
import glob
import json
import pandas as pd
import ollama
import re
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ==================== IMPORTS ====================

from rag_enhanced_system import EnhancedRAGSystem, extract_commands_only, normalize_protocols, filter_unwanted_commands, build_clean_config
from cisco_validator import CiscoSyntaxValidator, RequirementCoverageValidator
from batfish_verifier import BatfishVerifier, BatfishError, BatfishValidationResult

# ==================== CONFIG ====================

REQUIREMENTS_DIR = "requirements"
OUTPUT_FILE = "verification_results_v5_batfish.csv"
RAG_DATASET = "generated_data_improved2.csv"
MODEL_NAME = "zephyr-finetuned:latest"
CHECKPOINT_FILE = "checkpoint_v5_batfish.json"
MAX_REPAIR_ATTEMPTS = 3
MIN_SCORE = 0.95

# ==================== PROMPTS ====================

def get_classifier_prompt() -> str:
    return """You are a network administrator. Classify the network requirement into one of these categories:
    - CP: Configuration Properties (interface settings, IP addressing, basic config)
    - RP: Routing Protocol (OSPF, BGP, EIGRP, static routing)
    - ACL: Access Control List (security policies, filtering)
    - TN: Tunnels (VPN, GRE, IPsec)
    
    Return only the acronym (CP, RP, ACL, or TN)."""

def get_goal_decomposition_prompt(requirement: str) -> str:
    return f"""As a network administrator, analyze this requirement and break it down into specific configuration steps.

Requirement: {requirement}

Provide output in this exact format:
Goal: [clear, concise goal statement]
Steps:
1. [Step 1]
2. [Step 2]
3. [Step 3]
...

Include only essential steps needed to implement the requirement."""

def get_enhanced_prompt(requirement: str, guidance: Dict, steps: str = "") -> str:
    required_text = ""
    if guidance.get('required_commands'):
        required_text = "MANDATORY COMMANDS (MUST BE INCLUDED):\n"
        for cmd in guidance['required_commands']:
            required_text += f"  • {cmd}\n"
    
    pattern_text = ""
    if guidance.get('pattern_examples'):
        pattern_text = f"\nREFERENCE PATTERNS FROM WORKING CONFIGS:\n{guidance['pattern_examples']}\n"
    
    intent_text = f"\nINTENT: {guidance.get('intent_type', 'general')}"
    device_text = f"\nDEVICE TYPE: {guidance.get('device_type', 'router')}"
    complexity_text = f"\nCOMPLEXITY: {guidance.get('complexity', 'medium')}"
    
    verification_text = ""
    if guidance.get('verification_commands'):
        verification_text = f"\nVERIFICATION COMMANDS (for testing):\n  • " + "\n  • ".join(guidance['verification_commands'])
    
    steps_text = f"\nCONFIGURATION STEPS:\n{steps}" if steps else ""
    
    return f"""You are a senior Cisco IOS engineer generating CONFIGURATION ONLY.

REQUIREMENT: {requirement}
{intent_text}{device_text}{complexity_text}
{steps_text}

{required_text}
{pattern_text}
{verification_text}

STRICT RULES:
1. Include ALL mandatory commands
2. NO router prompts (Router#, Router(config)#)
3. NO explanations or comments
4. NO 'end', 'exit', 'enable' at the end
5. Add 'no shutdown' to all interfaces
6. Use EXACT format:

DeviceName
~~~
command1
command2
command3
~~~

Generate the complete configuration now:"""

def get_batfish_repair_prompt(requirement: str, current_config: str, 
                              batfish_errors: List[BatfishError],
                              syntax_result: Dict) -> str:
    """Prompt for repairing configuration using Batfish errors"""
    
    error_text = ""
    for err in batfish_errors[:10]:
        error_text += f"  • Line {err.line}: {err.message}\n"
        if err.suggestion:
            error_text += f"    → Suggestion: {err.suggestion}\n"
    
    # Add syntax check details if available
    parse_status = syntax_result.get("parse_status", [])
    if parse_status:
        error_text += f"\nParse Status:\n"
        for status in parse_status:
            if status.get("Status") != "PASSED":
                error_text += f"  • {status.get('File', '')}: {status.get('Status', '')}\n"
    
    return f"""The following Cisco configuration has errors identified by Batfish:

REQUIREMENT: {requirement}

CURRENT CONFIGURATION:
{current_config}

BATFISH ERRORS:
{error_text}

Fix ALL errors and return the complete corrected configuration.
Use the exact format:
DeviceName
~~~
commands
~~~

IMPORTANT RULES:
1. Use ONLY valid Cisco IOS commands
2. NO router prompts (Router#, Router(config)#)
3. NO explanations or comments
4. ALL interfaces need 'no shutdown'

CORRECTED CONFIGURATION:"""

def get_classifier_repair_prompt(requirement: str, current_config: str, 
                                  errors: List[str]) -> str:
    """Prompt for repairing when Batfish API is not available"""
    
    error_text = "\n".join(f"  • {e}" for e in errors[:5])
    
    return f"""The following Cisco configuration has errors:

REQUIREMENT: {requirement}

CURRENT CONFIGURATION:
{current_config}

ERRORS:
{error_text}

Fix ALL errors and return the complete corrected configuration.
Use the exact format:
DeviceName
~~~
commands
~~~

CORRECTED CONFIGURATION:"""

# ==================== HELPER FUNCTIONS ====================

def call_model(prompt: str, temperature: float = 0.1, system_prompt: Optional[str] = None) -> str:
    """Call Ollama model"""
    try:
        messages = []
        if system_prompt:
            messages.append({'role': 'system', 'content': system_prompt})
        messages.append({'role': 'user', 'content': prompt})
        
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            options={'temperature': temperature, 'top_p': 0.9, 'num_predict': 2048, 'repeat_penalty': 1.1}
        )
        return response['message']['content'].strip()
    except Exception as e:
        print(f"   ⚠ Model call failed: {e}")
        return f"Error: {str(e)}"

def load_requirements(directory: str) -> List[str]:
    """Load requirements from directory"""
    requirements = []
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        return requirements
    
    for file in glob.glob(os.path.join(directory, "*.csv")):
        try:
            df = pd.read_csv(file, encoding='utf-8')
            req_col = None
            for col in df.columns:
                if 'requirement' in col.lower() or 'text' in col.lower():
                    req_col = col
                    break
            if not req_col:
                req_col = df.columns[0]
            
            for _, row in df.iterrows():
                req = str(row[req_col]).strip()
                if req and req.lower() not in ['nan', 'null', '']:
                    requirements.append(req)
        except Exception as e:
            print(f"⚠ Error loading {file}: {e}")
    
    return requirements

def load_checkpoint() -> Dict:
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {'last_index': -1, 'results': []}
    return {'last_index': -1, 'results': []}

def save_checkpoint(checkpoint: Dict):
    checkpoint['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
        json.dump(checkpoint, f, indent=2)

def print_evaluation(result: Dict, batfish_result: BatfishValidationResult = None):
    """Print full evaluation metrics including Batfish validation"""
    
    validation = result.get('validation')
    coverage = result.get('coverage', 0)
    overall_score = result.get('overall_score', 0)
    batfish_used = result.get('batfish_used', False)
    
    if validation:
        syntax_score = validation.syntax_score
        format_score = validation.format_score
        semantic_score = validation.semantic_score
        is_valid = validation.is_valid
        errors = len(validation.errors)
        warnings = len(validation.warnings)
        
        syntax_ok = "✅" if syntax_score >= 0.9 else "❌"
        format_ok = "✅" if format_score >= 0.9 else "❌"
        semantic_ok = "✅" if semantic_score >= 0.9 else "❌"
        coverage_ok = "✅" if coverage >= 0.9 else "❌"
        overall_ok = "✅" if overall_score >= MIN_SCORE else "❌"
    else:
        syntax_score = 0.0
        format_score = 0.0
        semantic_score = 0.0
        is_valid = False
        errors = 0
        warnings = 0
        syntax_ok = "❌"
        format_ok = "❌"
        semantic_ok = "❌"
        coverage_ok = "❌"
        overall_ok = "❌"
    
    print(f"\n    ┌──────────────────────────────────────────────────────────────────────┐")
    print(f"    │ 📊 EVALUATION METRICS                                                │")
    print(f"    ├──────────────────────────────────────────────────────────────────────┤")
    print(f"    │ Requirement Type:  {result.get('type', 'N/A')}                                              │")
    print(f"    │ Repair Attempts:   {result.get('repair_attempts', 0)}                                              │")
    print(f"    │ Batfish Used:      {batfish_used}                                                │")
    print(f"    ├──────────────────────────────────────────────────────────────────────┤")
    print(f"    │ Overall Score:     {overall_score:.3f}     {overall_ok}                                     │")
    print(f"    │ Syntax Score:      {syntax_score:.3f}     {syntax_ok}                                     │")
    print(f"    │ Format Score:      {format_score:.3f}     {format_ok}                                     │")
    print(f"    │ Semantic Score:    {semantic_score:.3f}     {semantic_ok}                                     │")
    print(f"    │ Coverage:          {coverage:.3f}     {coverage_ok}                                     │")
    print(f"    ├──────────────────────────────────────────────────────────────────────┤")
    print(f"    │ Is Valid:          {is_valid}                                                     │")
    print(f"    │ Errors:            {errors}                                                     │")
    print(f"    │ Warnings:          {warnings}                                                     │")
    print(f"    │ Commands:          {len(result.get('commands', []))}                                                     │")
    print(f"    │ Total Time:        {result.get('total_time', 0):.1f}s                                                │")
    print(f"    └──────────────────────────────────────────────────────────────────────┘")
    
    # Show Batfish errors if any
    if batfish_result and batfish_result.errors:
        print(f"\n    ⚠ Batfish Errors:")
        for err in batfish_result.errors[:5]:
            print(f"      • Line {err.line}: {err.message}")
            if err.suggestion:
                print(f"        → Suggestion: {err.suggestion}")
        if len(batfish_result.errors) > 5:
            print(f"      ... and {len(batfish_result.errors) - 5} more")
    
    # Show missing requirements
    if result.get('missing'):
        print(f"\n    ⚠ Missing Requirements:")
        for m in result['missing'][:5]:
            print(f"      • {m}")
        if len(result['missing']) > 5:
            print(f"      ... and {len(result['missing']) - 5} more")
    
    # Show commands preview
    commands = result.get('commands', [])
    if commands:
        print(f"\n    📝 Commands preview:")
        for cmd in commands[:5]:
            print(f"      • {cmd}")
        if len(commands) > 5:
            print(f"      ... and {len(commands) - 5} more")

def process_requirement_v5(requirement: str, rag_system: EnhancedRAGSystem, 
                           validator: CiscoSyntaxValidator, 
                           coverage_validator: RequirementCoverageValidator,
                           batfish_verifier: BatfishVerifier) -> Dict:
    """
    Process a single requirement with Batfish validation
    """
    
    total_start = time.time()
    
    print(f"\n{'='*80}")
    print(f"Processing: {requirement[:80]}...")
    print('='*80)
    
    # ============================================================
    # STEP 1: Classify requirement
    # ============================================================
    print("\n[1] Classifying requirement type...")
    start_time = time.time()
    req_type = call_model(
        f"Classify this network requirement: {requirement}",
        system_prompt=get_classifier_prompt()
    )
    type_time = time.time() - start_time
    print(f"   ✓ Type: {req_type} ({type_time:.2f}s)")
    
    # ============================================================
    # STEP 2: Decompose into steps
    # ============================================================
    print("\n[2] Decomposing requirement into steps...")
    start_time = time.time()
    steps = call_model(
        requirement,
        system_prompt=get_goal_decomposition_prompt(requirement)
    )
    steps_time = time.time() - start_time
    print(f"   ✓ Steps generated ({steps_time:.2f}s)")
    
    # ============================================================
    # STEP 3: Get RAG guidance
    # ============================================================
    print("\n[3] Extracting enhanced guidance from RAG...")
    start_time = time.time()
    guidance = rag_system.retrieve_guidance(requirement)
    rag_time = time.time() - start_time
    print(f"   ✓ Intent: {guidance['intent_type']}")
    print(f"   ✓ Required: {len(guidance['required_commands'])} commands")
    print(f"   ✓ RAG time: {rag_time:.2f}s")
    
    # ============================================================
    # STEP 4: Generate configuration
    # ============================================================
    print("\n[4] Generating configuration...")
    start_time = time.time()
    prompt = get_enhanced_prompt(requirement, guidance, steps)
    raw_config = call_model(prompt, temperature=0.1)
    
    # Extract and clean
    device, commands = extract_commands_only(raw_config)
    commands = normalize_protocols(commands)
    commands = filter_unwanted_commands(commands)
    
    # Remove duplicates
    seen = set()
    unique = []
    for c in commands:
        if c and c.lower() not in seen:
            seen.add(c.lower())
            unique.append(c)
    
    final_config = build_clean_config(device, unique)
    config_time = time.time() - start_time
    print(f"   ✓ Configuration generated ({config_time:.2f}s)")
    print(f"   ✓ Commands: {len(unique)}")
    
    # ============================================================
    # STEP 5: BATFISH VALIDATION
    # ============================================================
    print("\n[5] Validating with Batfish API...")
    
    batfish_used = batfish_verifier.initialized
    current_commands = unique
    current_config = final_config
    repair_attempts = 0
    overall_score = 0.0
    coverage = 0.0
    validation_result = None
    missing = []
    batfish_result = None
    final_batfish_result = None
    
    while repair_attempts < MAX_REPAIR_ATTEMPTS:
        repair_attempts += 1
        
        # Validate with Batfish
        batfish_start = time.time()
        batfish_result = batfish_verifier.validate_config(current_config, device)
        batfish_time = time.time() - batfish_start
        
        # Also validate with local validator for coverage
        validation_result = validator.validate(current_commands)
        coverage, missing = coverage_validator.validate(requirement, current_commands)
        overall_score = validation_result.overall_score if validation_result else 0.0
        
        # Determine if valid
        is_valid = batfish_result.is_valid and overall_score >= MIN_SCORE
        
        print(f"   ✓ Batfish validation: {batfish_time:.2f}s")
        print(f"      Errors: {len(batfish_result.errors) if batfish_result else 0}")
        print(f"      Valid: {is_valid}")
        
        # Check if we're done
        if is_valid:
            print(f"   ✓ Valid config achieved on attempt {repair_attempts}!")
            final_batfish_result = batfish_result
            break
        
        # If this is the last attempt, break
        if repair_attempts >= MAX_REPAIR_ATTEMPTS:
            print(f"   ⚠ Max repair attempts ({MAX_REPAIR_ATTEMPTS}) reached")
            final_batfish_result = batfish_result
            break
        
        # ============================================================
        # STEP 6: REPAIR WITH BATFISH ERRORS
        # ============================================================
        print(f"\n[6] Repairing with Batfish feedback (attempt {repair_attempts + 1}/{MAX_REPAIR_ATTEMPTS})...")
        
        if batfish_result and batfish_result.errors:
            # Use detailed Batfish errors
            repair_prompt = get_batfish_repair_prompt(
                requirement, 
                current_config, 
                batfish_result.errors,
                batfish_result.details
            )
            repair_response = call_model(repair_prompt, temperature=0.1)
            
            if repair_response and not repair_response.startswith('Error:'):
                new_device, new_commands = extract_commands_only(repair_response)
                new_commands = normalize_protocols(new_commands)
                new_commands = filter_unwanted_commands(new_commands)
                
                if new_commands:
                    current_commands = new_commands
                    current_config = build_clean_config(device or new_device, current_commands)
                    print(f"      ✓ Repair generated {len(current_commands)} commands")
                else:
                    print(f"      ⚠ Repair failed to generate valid commands")
                    break
            else:
                print(f"      ⚠ Repair failed: {repair_response[:100] if repair_response else 'No response'}")
                break
        else:
            # Fallback: use local validator errors
            if validation_result and validation_result.errors:
                # Convert validation errors to BatfishError format
                batfish_errors = []
                for err in validation_result.errors:
                    batfish_errors.append(BatfishError(
                        line=err.line,
                        command=err.command,
                        error_type=err.error_type,
                        message=err.message,
                        suggestion=err.suggestion
                    ))
                
                repair_prompt = get_batfish_repair_prompt(
                    requirement, 
                    current_config, 
                    batfish_errors,
                    {}
                )
                repair_response = call_model(repair_prompt, temperature=0.1)
                
                if repair_response and not repair_response.startswith('Error:'):
                    new_device, new_commands = extract_commands_only(repair_response)
                    new_commands = normalize_protocols(new_commands)
                    new_commands = filter_unwanted_commands(new_commands)
                    
                    if new_commands:
                        current_commands = new_commands
                        current_config = build_clean_config(device or new_device, current_commands)
                        print(f"      ✓ Local repair generated {len(current_commands)} commands")
                    else:
                        print(f"      ⚠ Local repair failed to generate valid commands")
                        break
                else:
                    break
    
    # Final validation
    validation_result = validator.validate(current_commands)
    coverage, missing = coverage_validator.validate(requirement, current_commands)
    overall_score = validation_result.overall_score if validation_result else 0.0
    
    # Final Batfish validation
    if batfish_verifier.initialized:
        final_batfish_result = batfish_verifier.validate_config(current_config, device)
    
    final_config = build_clean_config(device, current_commands)
    total_time = time.time() - total_start
    
    result = {
        'requirement': requirement,
        'type': req_type,
        'type_time': type_time,
        'steps': steps,
        'steps_time': steps_time,
        'guidance': guidance,
        'rag_time': rag_time,
        'config_time': config_time,
        'final_config': final_config,
        'commands': current_commands,
        'validation': validation_result,
        'coverage': coverage,
        'missing': missing,
        'overall_score': overall_score,
        'repair_attempts': repair_attempts,
        'total_time': total_time,
        'batfish_used': batfish_used,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # Print evaluation
    print_evaluation(result, final_batfish_result)
    
    return result

def save_results(results: List[Dict], filename: str):
    """Save results to CSV with ALL evaluation metrics"""
    rows = []
    for r in results:
        validation = r.get('validation')
        rows.append({
            'Requirement': r['requirement'][:100],
            'Type': r.get('type', ''),
            'Type Time': r.get('type_time', 0),
            'Steps': r.get('steps', '')[:200],
            'Steps Time': r.get('steps_time', 0),
            'RAG Time': r.get('rag_time', 0),
            'Config Time': r.get('config_time', 0),
            'Coverage': r.get('coverage', 0),
            'Overall Score': r.get('overall_score', 0),
            'Syntax Score': validation.syntax_score if validation else 0,
            'Format Score': validation.format_score if validation else 0,
            'Semantic Score': validation.semantic_score if validation else 0,
            'Errors': len(validation.errors) if validation else 0,
            'Warnings': len(validation.warnings) if validation else 0,
            'Missing Requirements': '; '.join(r.get('missing', [])[:3]),
            'Repair Attempts': r.get('repair_attempts', 0),
            'Is Valid': r.get('overall_score', 0) >= MIN_SCORE,
            'Batfish Used': r.get('batfish_used', False),
            'Total Time': r.get('total_time', 0),
            'Configuration': r.get('final_config', ''),
            'Commands': '; '.join(r.get('commands', [])[:10]),
            'Timestamp': r.get('timestamp', '')
        })
    
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"✓ Results saved to {filename} ({len(rows)} rows)")

def main():
    """Main pipeline with Batfish integration"""
    
    print("\n" + "="*80)
    print("ENHANCED CISCO CONFIGURATION GENERATOR V5")
    print("With Batfish API Integration - http://192.168.56.110:5000")
    print("="*80)
    
    start_time = time.time()
    
    # Step 1: Load requirements
    print(f"\n[1] Loading requirements from '{REQUIREMENTS_DIR}'...")
    requirements = load_requirements(REQUIREMENTS_DIR)
    print(f"✓ Loaded {len(requirements)} requirements")
    
    if not requirements:
        print("❌ No requirements found!")
        sys.exit(1)
    
    # Step 2: Load checkpoint
    print(f"\n[2] Loading checkpoint...")
    checkpoint = load_checkpoint()
    results = checkpoint.get('results', [])
    last_index = checkpoint.get('last_index', -1)
    
    if results:
        print(f"   ✓ Resuming from index {last_index + 1} ({len(results)} already processed)")
    else:
        print("   ✓ Starting from beginning")
    
    # Step 3: Initialize RAG system
    print(f"\n[3] Initializing RAG system...")
    rag_system = EnhancedRAGSystem(RAG_DATASET)
    
    # Step 4: Initialize validators
    print(f"\n[4] Initializing validators...")
    validator = CiscoSyntaxValidator()
    coverage_validator = RequirementCoverageValidator()
    
    # Step 5: Initialize Batfish Verifier
    print(f"\n[5] Connecting to Batfish API...")
    batfish_verifier = BatfishVerifier(host="192.168.56.110", port=5000)
    batfish_verifier.initialize()
    
    # Step 6: Process requirements
    print(f"\n[6] Processing {len(requirements) - len(results)} remaining requirements...")
    
    for i in range(last_index + 1, len(requirements)):
        req = requirements[i]
        
        try:
            result = process_requirement_v5(req, rag_system, validator, coverage_validator, batfish_verifier)
            results.append(result)
            
            # Save checkpoint
            checkpoint['last_index'] = i
            checkpoint['results'] = results
            save_checkpoint(checkpoint)
            
            # Save results after each requirement
            save_results(results, OUTPUT_FILE)
            
        except KeyboardInterrupt:
            print("\n\n⚠ Interrupted by user. Saving checkpoint...")
            checkpoint['last_index'] = i - 1
            checkpoint['results'] = results
            save_checkpoint(checkpoint)
            print(f"   ✓ Checkpoint saved. Run again to continue from index {i}")
            sys.exit(0)
        except Exception as e:
            print(f"   ❌ Error processing requirement: {e}")
            import traceback
            traceback.print_exc()
            checkpoint['last_index'] = i
            checkpoint['results'] = results
            save_checkpoint(checkpoint)
    
    # Final summary
    total_time = time.time() - start_time
    
    valid_count = sum(1 for r in results if r.get('overall_score', 0) >= MIN_SCORE)
    coverage_count = sum(1 for r in results if r.get('coverage', 0) >= 0.9)
    syntax_count = sum(1 for r in results if r.get('validation') and r['validation'].syntax_score >= 0.9)
    format_count = sum(1 for r in results if r.get('validation') and r['validation'].format_score >= 0.9)
    batfish_count = sum(1 for r in results if r.get('batfish_used', False))
    
    mean_score = sum(r.get('overall_score', 0) for r in results) / len(results) if results else 0
    mean_syntax = sum(r.get('validation').syntax_score for r in results if r.get('validation')) / len(results) if results else 0
    mean_coverage = sum(r.get('coverage', 0) for r in results) / len(results) if results else 0
    mean_time = sum(r.get('total_time', 0) for r in results) / len(results) if results else 0
    
    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETE!")
    print("="*80)
    print(f"\n📊 FINAL RESULTS SUMMARY:")
    print(f"   ┌────────────────────────────────────────────────────┐")
    print(f"   │ METRIC                     VALUE                  │")
    print(f"   ├────────────────────────────────────────────────────┤")
    print(f"   │ Total Requirements:        {len(results)}                       │")
    print(f"   │ Batfish Used:              {batfish_count} ({batfish_count/len(results)*100:.1f}%)          │")
    print(f"   │ Valid (>= {MIN_SCORE}):      {valid_count} ({valid_count/len(results)*100:.1f}%)           │")
    print(f"   ├────────────────────────────────────────────────────┤")
    print(f"   │ Coverage OK (>= 90%):      {coverage_count} ({coverage_count/len(results)*100:.1f}%)           │")
    print(f"   │ Syntax OK (>= 90%):        {syntax_count} ({syntax_count/len(results)*100:.1f}%)           │")
    print(f"   │ Format OK (>= 90%):        {format_count} ({format_count/len(results)*100:.1f}%)           │")
    print(f"   ├────────────────────────────────────────────────────┤")
    print(f"   │ Mean Overall Score:        {mean_score:.3f}                       │")
    print(f"   │ Mean Syntax Score:         {mean_syntax:.3f}                       │")
    print(f"   │ Mean Coverage Score:       {mean_coverage:.3f}                       │")
    print(f"   ├────────────────────────────────────────────────────┤")
    print(f"   │ Mean Time:                 {mean_time:.1f}s                       │")
    print(f"   │ Total Time:                {total_time:.1f}s ({total_time/60:.1f} min)   │")
    print(f"   └────────────────────────────────────────────────────┘")
    print(f"\n📁 Output: {OUTPUT_FILE}")
    
    # Clean up checkpoint if all done
    if len(results) == len(requirements):
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)
            print(f"   🗑 Checkpoint removed (all requirements processed)")

if __name__ == "__main__":
    main()