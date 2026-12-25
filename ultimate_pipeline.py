"""
ULTIMATE CONFIGURATION GENERATION PIPELINE - 95%+ Target
FIXED: Classifier returns only acronym, JSON serializable, 0.8 threshold for checkmark
COMPLETE FIX - Handles both ValidationScore objects and dicts
"""

import os
import sys
import time
import glob
import json
import hashlib
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import pandas as pd
import ollama
import warnings
warnings.filterwarnings('ignore')

from rag_enhanced_system import EnhancedRAGSystem, extract_commands_only, normalize_protocols, filter_unwanted_commands, build_clean_config
from ultimate_validator import UltimateValidator, ValidationScore

# ==================== CONFIG ====================

REQUIREMENTS_DIR = "requirements"
OUTPUT_FILE = "ultimate_results.csv"
RAG_DATASET = "generated_data_improved2.csv"
MODEL_NAME = "zephyr-finetuned:latest"
CHECKPOINT_FILE = "ultimate_checkpoint.json"
MAX_REPAIR_ATTEMPTS = 3
MIN_SCORE = 0.80
USE_CACHE = True

# Batfish Configuration
BATFISH_HOST = "192.168.56.110"
BATFISH_PORT = 5000

# ==================== CACHE ====================

class ConfigCache:
    """Intelligent cache for configurations"""
    def __init__(self):
        self.cache = {}
        self.hits = 0
        self.misses = 0
    
    def _get_key(self, requirement: str) -> str:
        return hashlib.md5(requirement.encode()).hexdigest()
    
    def get(self, requirement: str) -> Optional[Dict]:
        key = self._get_key(requirement)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None
    
    def set(self, requirement: str, result: Dict):
        key = self._get_key(requirement)
        # Remove non-serializable objects before caching
        cache_result = result.copy()
        if 'validation_score' in cache_result:
            v = cache_result['validation_score']
            if hasattr(v, '__dict__'):
                cache_result['validation_score'] = {
                    'syntax_score': v.syntax_score,
                    'format_score': v.format_score,
                    'semantic_score': v.semantic_score,
                    'coverage_score': v.coverage_score,
                    'overall_score': v.overall_score,
                    'is_valid': v.is_valid,
                    'errors': v.errors,
                    'batfish_valid': v.batfish_valid,
                    'local_valid': v.local_valid,
                    'coverage_valid': v.coverage_valid
                }
        self.cache[key] = cache_result
    
    def get_stats(self) -> Dict:
        total = self.hits + self.misses
        return {'hits': self.hits, 'misses': self.misses, 'hit_rate': self.hits / total if total > 0 else 0}

# ==================== PROMPTS ====================

def get_classifier_prompt() -> str:
    return """Classify this network requirement into ONE of these categories:
    - CP: Configuration Properties (interface settings, IP addressing, basic config)
    - RP: Routing Protocol (OSPF, BGP, EIGRP, static routing)
    - ACL: Access Control List (security policies, filtering)
    - TN: Tunnels (VPN, GRE, IPsec)
    
    Return ONLY the acronym (CP, RP, ACL, or TN). NOTHING ELSE. No explanations, no examples."""

def get_goal_decomposition_prompt(requirement: str) -> str:
    return f"""Analyze this requirement and list ONLY the configuration steps.

Requirement: {requirement}

Return ONLY the numbered steps, nothing else:
1. [Step 1]
2. [Step 2]
3. [Step 3]
..."""

def get_enhanced_prompt(requirement: str, guidance: Dict, steps: str = "") -> str:
    required_text = ""
    if guidance.get('required_commands'):
        required_text = "MANDATORY COMMANDS:\n" + "\n".join(f"  • {cmd}" for cmd in guidance['required_commands'])
    
    pattern_text = ""
    if guidance.get('pattern_examples'):
        pattern_text = f"\nREFERENCE PATTERNS:\n{guidance['pattern_examples']}\n"
    
    intent_text = f"\nINTENT: {guidance.get('intent_type', 'general')}"
    device_text = f"\nDEVICE TYPE: {guidance.get('device_type', 'router')}"
    
    steps_text = f"\nCONFIGURATION STEPS:\n{steps}" if steps else ""
    
    return f"""You are a senior Cisco IOS engineer. Generate ONLY the Cisco IOS commands.

REQUIREMENT: {requirement}
{intent_text}{device_text}
{steps_text}

{required_text}
{pattern_text}

STRICT RULES:
1. Generate ONLY Cisco IOS commands - NO explanations
2. NO router prompts (Router#, Router(config)#)
3. NO comments or markdown
4. NO 'end', 'exit', 'enable'
5. Add 'no shutdown' to interfaces
6. Use EXACT format:

DeviceName
~~~
command1
command2
command3
~~~

Generate ONLY the configuration:"""

def get_self_critic_prompt(requirement: str, config: str, score) -> str:
    errors_text = ""
    if hasattr(score, 'errors'):
        for err in score.errors[:5]:
            if isinstance(err, dict):
                errors_text += f"  • {err.get('message', '')}\n"
                if err.get('suggestion'):
                    errors_text += f"    → {err.get('suggestion')}\n"
            else:
                errors_text += f"  • {str(err)}\n"
    else:
        errors_text = "No specific errors found"
    
    return f"""Fix ONLY the errors in this Cisco configuration.

REQUIREMENT: {requirement}

CURRENT CONFIGURATION:
{config}

ERRORS TO FIX:
{errors_text if errors_text else "No issues"}

Return ONLY the corrected configuration, no explanations. Use exact format:
DeviceName
~~~
commands
~~~

CORRECTED CONFIGURATION:"""

def get_ultimate_repair_prompt(requirement: str, config: str, errors: List[Dict]) -> str:
    error_text = ""
    for err in errors[:10]:
        source = err.get('type', 'unknown').upper()
        error_text += f"  • [{source}] {err.get('message', '')}\n"
        if err.get('suggestion'):
            error_text += f"    → Fix: {err.get('suggestion')}\n"
    
    return f"""Fix ALL errors in this Cisco configuration.

REQUIREMENT: {requirement}

CURRENT CONFIGURATION:
{config}

ERRORS:
{error_text}

Return ONLY the corrected configuration, no explanations. Use exact format:
DeviceName
~~~
commands
~~~

CORRECTED CONFIGURATION:"""

# ==================== HELPER FUNCTIONS ====================

def get_score_value(obj, attr, default=0.0):
    """Safely get attribute from ValidationScore or dict"""
    if hasattr(obj, attr):
        return getattr(obj, attr, default)
    elif isinstance(obj, dict):
        return obj.get(attr, default)
    return default

def call_model(prompt: str, temperature: float = 0.1, system_prompt: Optional[str] = None) -> str:
    """Call Ollama model with timeout and error handling"""
    try:
        messages = []
        if system_prompt:
            messages.append({'role': 'system', 'content': system_prompt})
        messages.append({'role': 'user', 'content': prompt})
        
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            options={
                'temperature': temperature,
                'top_p': 0.9,
                'num_predict': 512,
                'repeat_penalty': 1.1,
                'num_ctx': 2048
            }
        )
        return response['message']['content'].strip()
    except Exception as e:
        print(f"   ⚠ Model call failed: {e}")
        return f"Error: {str(e)}"

def extract_acronym(text: str) -> str:
    """Extract acronym from classifier response (CP, RP, ACL, TN)"""
    text = text.strip().upper()
    for acronym in ['CP', 'RP', 'ACL', 'TN']:
        if acronym in text:
            return acronym
    return 'CP'

def load_requirements(directory: str) -> List[str]:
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
    """Save checkpoint with JSON serializable data only"""
    try:
        serializable_checkpoint = {
            'last_index': checkpoint.get('last_index', -1),
            'timestamp': checkpoint.get('timestamp', datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        }
        
        results = checkpoint.get('results', [])
        serializable_results = []
        for r in results:
            clean_result = {}
            for key, value in r.items():
                if key == 'validation_score':
                    if hasattr(value, '__dict__'):
                        clean_result[key] = {
                            'syntax_score': value.syntax_score,
                            'format_score': value.format_score,
                            'semantic_score': value.semantic_score,
                            'coverage_score': value.coverage_score,
                            'overall_score': value.overall_score,
                            'is_valid': value.is_valid,
                            'errors': value.errors,
                            'batfish_valid': value.batfish_valid,
                            'local_valid': value.local_valid,
                            'coverage_valid': value.coverage_valid
                        }
                    elif isinstance(value, dict):
                        clean_result[key] = value
                    else:
                        clean_result[key] = str(value)
                elif key == 'guidance':
                    if isinstance(value, dict):
                        clean_guidance = {}
                        for gk, gv in value.items():
                            if isinstance(gv, (str, int, float, bool, list, dict)) or gv is None:
                                clean_guidance[gk] = gv
                            else:
                                clean_guidance[gk] = str(gv)
                        clean_result[key] = clean_guidance
                    else:
                        clean_result[key] = str(value)
                else:
                    try:
                        json.dumps({key: value})
                        clean_result[key] = value
                    except:
                        clean_result[key] = str(value)
            serializable_results.append(clean_result)
        
        serializable_checkpoint['results'] = serializable_results
        
        with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
            json.dump(serializable_checkpoint, f, indent=2, default=str)
    except Exception as e:
        print(f"   ⚠ Error saving checkpoint: {e}")

def print_evaluation(result: Dict, score):
    """Print evaluation with 0.80 threshold for checkmark"""
    
    overall = get_score_value(score, 'overall_score', 0.0)
    syntax = get_score_value(score, 'syntax_score', 0.0)
    format_s = get_score_value(score, 'format_score', 0.0)
    semantic = get_score_value(score, 'semantic_score', 0.0)
    coverage = get_score_value(score, 'coverage_score', 0.0)
    is_valid = get_score_value(score, 'is_valid', False)
    batfish_valid = get_score_value(score, 'batfish_valid', False)
    local_valid = get_score_value(score, 'local_valid', False)
    errors = get_score_value(score, 'errors', [])
    
    overall_ok = "✅" if overall >= 0.80 else "❌"
    syntax_ok = "✅" if syntax >= 0.80 else "❌"
    format_ok = "✅" if format_s >= 0.80 else "❌"
    semantic_ok = "✅" if semantic >= 0.80 else "❌"
    coverage_ok = "✅" if coverage >= 0.80 else "❌"
    
    print(f"\n    ┌──────────────────────────────────────────────────────────────────────┐")
    print(f"    │ 📊 EVALUATION METRICS                                                │")
    print(f"    ├──────────────────────────────────────────────────────────────────────┤")
    print(f"    │ Type:     {result.get('type', 'N/A')[:30]}...                          │")
    print(f"    │ Attempts: {result.get('repair_attempts', 0)}                                              │")
    print(f"    │ Cache:    {result.get('cache_hit', False)}                                                │")
    print(f"    ├──────────────────────────────────────────────────────────────────────┤")
    print(f"    │ Overall:  {overall:.3f}     {overall_ok}                                     │")
    print(f"    │ Syntax:   {syntax:.3f}     {syntax_ok}                                     │")
    print(f"    │ Format:   {format_s:.3f}     {format_ok}                                     │")
    print(f"    │ Semantic: {semantic:.3f}     {semantic_ok}                                     │")
    print(f"    │ Coverage: {coverage:.3f}     {coverage_ok}                                     │")
    print(f"    ├──────────────────────────────────────────────────────────────────────┤")
    print(f"    │ Valid:    {overall >= 0.80}                                                     │")
    print(f"    │ Batfish:  {batfish_valid}                                                     │")
    print(f"    │ Local:    {local_valid}                                                     │")
    print(f"    │ Errors:   {len(errors)}                                                     │")
    print(f"    │ Commands: {len(result.get('commands', []))}                                                     │")
    print(f"    │ Time:     {result.get('total_time', 0):.1f}s                                                │")
    print(f"    └──────────────────────────────────────────────────────────────────────┘")
    
    if errors:
        print(f"\n    ⚠ Errors:")
        for err in errors[:5]:
            if isinstance(err, dict):
                print(f"      • [{err.get('type', '').upper()}] {err.get('message', '')}")
                if err.get('suggestion'):
                    print(f"        → {err.get('suggestion')}")
            else:
                print(f"      • {str(err)}")
        if len(errors) > 5:
            print(f"      ... and {len(errors) - 5} more")
    
    commands = result.get('commands', [])
    if commands:
        print(f"\n    📝 Commands:")
        for cmd in commands[:5]:
            print(f"      • {cmd}")
        if len(commands) > 5:
            print(f"      ... and {len(commands) - 5} more")

def process_requirement(requirement: str, rag_system: EnhancedRAGSystem, 
                        ultimate_validator: UltimateValidator,
                        cache: ConfigCache) -> Dict:
    
    total_start = time.time()
    print(f"\n{'='*80}")
    print(f"Processing: {requirement[:80]}...")
    print('='*80)
    
    # Check cache
    cached = cache.get(requirement) if USE_CACHE else None
    if cached:
        print(f"   ✓ Cache hit!")
        cached['cache_hit'] = True
        cached['total_time'] = time.time() - total_start
        return cached
    
    # Step 1: Classify
    print("\n[1] Classifying...")
    start = time.time()
    response = call_model(f"Classify: {requirement}", system_prompt=get_classifier_prompt(), temperature=0.1)
    req_type = extract_acronym(response)
    type_time = time.time() - start
    print(f"   ✓ {req_type} ({type_time:.2f}s)")
    
    # Step 2: Decompose
    print("\n[2] Decomposing...")
    start = time.time()
    steps = call_model(requirement, system_prompt=get_goal_decomposition_prompt(requirement))
    steps_time = time.time() - start
    print(f"   ✓ Steps ({steps_time:.2f}s)")
    
    # Step 3: RAG
    print("\n[3] RAG retrieval...")
    start = time.time()
    guidance = rag_system.retrieve_guidance(requirement)
    rag_time = time.time() - start
    print(f"   ✓ {guidance['intent_type']} ({rag_time:.2f}s)")
    
    # Step 4: Generate
    print("\n[4] Generating...")
    start = time.time()
    prompt = get_enhanced_prompt(requirement, guidance, steps)
    raw_config = call_model(prompt, temperature=0.1)
    device, commands = extract_commands_only(raw_config)
    commands = normalize_protocols(commands)
    commands = filter_unwanted_commands(commands)
    seen = set()
    unique = []
    for c in commands:
        if c and c.lower() not in seen:
            seen.add(c.lower())
            unique.append(c)
    final_config = build_clean_config(device, unique)
    config_time = time.time() - start
    print(f"   ✓ {len(unique)} commands ({config_time:.2f}s)")
    
    # Step 5: Validate
    print("\n[5] Validating...")
    score = ultimate_validator.validate(final_config, requirement, device)
    print(f"   ✓ Overall: {score.overall_score:.3f} ({score.time:.2f}s)")
    
    # Step 6: Self-Critic
    self_critic_used = False
    if score.overall_score < 0.80:
        print("\n[6] Self-Critic...")
        start = time.time()
        critic_prompt = get_self_critic_prompt(requirement, final_config, score)
        critic_response = call_model(critic_prompt, temperature=0.1)
        
        if critic_response and not critic_response.startswith('Error:'):
            new_device, new_commands = extract_commands_only(critic_response)
            new_commands = normalize_protocols(new_commands)
            new_commands = filter_unwanted_commands(new_commands)
            if new_commands:
                unique = new_commands
                final_config = build_clean_config(device or new_device, unique)
                self_critic_used = True
                score = ultimate_validator.validate(final_config, requirement, device)
                print(f"   ✓ Improved: {score.overall_score:.3f}")
            else:
                print(f"   ⚠ No improvement")
        else:
            print(f"   ⚠ Failed")
    
    # Step 7: Repair loop
    repair_attempts = 0
    current_config = final_config
    current_commands = unique
    
    while repair_attempts < MAX_REPAIR_ATTEMPTS and score.overall_score < 0.80:
        repair_attempts += 1
        print(f"\n[7] Repair {repair_attempts}/{MAX_REPAIR_ATTEMPTS}...")
        
        errors_list = score.errors if hasattr(score, 'errors') else []
        repair_prompt = get_ultimate_repair_prompt(requirement, current_config, errors_list)
        repair_response = call_model(repair_prompt, temperature=0.1)
        
        if repair_response and not repair_response.startswith('Error:'):
            new_device, new_commands = extract_commands_only(repair_response)
            new_commands = normalize_protocols(new_commands)
            new_commands = filter_unwanted_commands(new_commands)
            if new_commands:
                current_commands = new_commands
                current_config = build_clean_config(device or new_device, current_commands)
                score = ultimate_validator.validate(current_config, requirement, device)
                print(f"   ✓ New score: {score.overall_score:.3f}")
                if score.overall_score >= 0.80:
                    print(f"   ✓ Valid config achieved!")
                    break
            else:
                print(f"   ⚠ Repair failed")
                break
        else:
            print(f"   ⚠ Repair failed")
            break
    
    final_config = current_config
    total_time = time.time() - total_start
    
    result = {
        'requirement': requirement,
        'type': req_type,
        'type_time': type_time,
        'steps': steps,
        'steps_time': steps_time,
        'rag_time': rag_time,
        'config_time': config_time,
        'final_config': final_config,
        'commands': current_commands,
        'validation_score': score,
        'overall_score': score.overall_score,
        'repair_attempts': repair_attempts,
        'total_time': total_time,
        'cache_hit': False,
        'self_critic_used': self_critic_used,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    if USE_CACHE and score.overall_score >= 0.80:
        cache.set(requirement, result)
    
    print_evaluation(result, score)
    return result

def save_results(results: List[Dict], filename: str):
    """Save results with proper handling of both ValidationScore objects and dicts"""
    rows = []
    for r in results:
        v = r.get('validation_score')
        
        # Handle both ValidationScore objects and dicts
        if hasattr(v, 'syntax_score'):
            # It's a ValidationScore object
            syntax_score = v.syntax_score
            format_score = v.format_score
            semantic_score = v.semantic_score
            coverage_score = v.coverage_score
            errors = len(v.errors) if hasattr(v, 'errors') else 0
        elif isinstance(v, dict):
            # It's a dict from checkpoint
            syntax_score = v.get('syntax_score', 0)
            format_score = v.get('format_score', 0)
            semantic_score = v.get('semantic_score', 0)
            coverage_score = v.get('coverage_score', 0)
            errors = len(v.get('errors', []))
        else:
            syntax_score = 0
            format_score = 0
            semantic_score = 0
            coverage_score = 0
            errors = 0
        
        rows.append({
            'Requirement': r['requirement'][:100],
            'Type': r.get('type', ''),
            'Type Time': r.get('type_time', 0),
            'Steps Time': r.get('steps_time', 0),
            'RAG Time': r.get('rag_time', 0),
            'Config Time': r.get('config_time', 0),
            'Syntax Score': syntax_score,
            'Format Score': format_score,
            'Semantic Score': semantic_score,
            'Coverage Score': coverage_score,
            'Overall Score': r.get('overall_score', 0),
            'Errors': errors,
            'Is Valid': r.get('overall_score', 0) >= 0.80,
            'Repair Attempts': r.get('repair_attempts', 0),
            'Cache Hit': r.get('cache_hit', False),
            'Self Critic': r.get('self_critic_used', False),
            'Total Time': r.get('total_time', 0),
            'Configuration': r.get('final_config', ''),
            'Commands': '; '.join(r.get('commands', [])[:10]),
            'Timestamp': r.get('timestamp', '')
        })
    
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"✓ Results saved to {filename} ({len(rows)} rows)")

def main():
    print("\n" + "="*80)
    print("🚀 ULTIMATE CONFIGURATION GENERATION PIPELINE")
    print("   Target: 80%+ | Batfish + Cisco Validator + Self-Critic")
    print("="*80)
    print("\nFEATURES:")
    print(f"  ✅ Batfish API Validation ({BATFISH_HOST}:{BATFISH_PORT})")
    print("  ✅ Cisco Syntax Validator")
    print("  ✅ Requirement Coverage Validator")
    print("  ✅ Parallel Validation")
    print("  ✅ Self-Critic Review")
    print("  ✅ Intelligent Caching")
    print("  ✅ Multi-Stage Repair")
    print("="*80)
    
    start_time = time.time()
    
    # Load requirements
    print(f"\n[1] Loading requirements from '{REQUIREMENTS_DIR}'...")
    requirements = load_requirements(REQUIREMENTS_DIR)
    print(f"✓ Loaded {len(requirements)} requirements")
    
    if not requirements:
        print("❌ No requirements found!")
        sys.exit(1)
    
    # Load checkpoint
    print(f"\n[2] Loading checkpoint...")
    checkpoint = load_checkpoint()
    results = checkpoint.get('results', [])
    last_index = checkpoint.get('last_index', -1)
    
    if results:
        print(f"   ✓ Resuming from index {last_index + 1} ({len(results)} already processed)")
    else:
        print("   ✓ Starting from beginning")
    
    # Initialize RAG
    print(f"\n[3] Initializing RAG system...")
    rag_system = EnhancedRAGSystem(RAG_DATASET)
    
    # Initialize Ultimate Validator
    print(f"\n[4] Initializing Ultimate Validator...")
    ultimate_validator = UltimateValidator(batfish_host=BATFISH_HOST, batfish_port=BATFISH_PORT)
    ultimate_validator.initialize()
    
    # Initialize Cache
    print(f"\n[5] Initializing Cache...")
    cache = ConfigCache()
    print(f"   ✓ Cache enabled: {USE_CACHE}")
    
    # Process requirements
    remaining = len(requirements) - len(results)
    print(f"\n[6] Processing {remaining} remaining requirements...")
    print(f"   ⏱ Estimated time: {remaining * 120:.0f}s ({remaining * 2:.1f} min)")
    
    for i in range(last_index + 1, len(requirements)):
        req = requirements[i]
        
        try:
            result = process_requirement(req, rag_system, ultimate_validator, cache)
            results.append(result)
            
            checkpoint['last_index'] = i
            checkpoint['results'] = results
            save_checkpoint(checkpoint)
            save_results(results, OUTPUT_FILE)
            
            progress = (i + 1) / len(requirements) * 100
            valid_count = sum(1 for r in results if r.get('overall_score', 0) >= 0.80)
            print(f"\n   📊 Progress: {i+1}/{len(requirements)} ({progress:.1f}%)")
            print(f"   ✅ Valid (>=80%): {valid_count}/{len(results)}")
            print(f"   ⏱ Total time: {time.time() - start_time:.1f}s")
            
        except KeyboardInterrupt:
            print("\n\n⚠ Interrupted. Saving checkpoint...")
            checkpoint['last_index'] = i - 1
            checkpoint['results'] = results
            save_checkpoint(checkpoint)
            print(f"   ✓ Checkpoint saved. Run again to continue from index {i}")
            sys.exit(0)
        except Exception as e:
            print(f"   ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            # Don't save checkpoint on error to avoid corrupting data
            # Just continue to next requirement
            continue
    
    # Final summary
    total_time = time.time() - start_time
    
    if results:
        valid_count = sum(1 for r in results if r.get('overall_score', 0) >= 0.80)
        cache_hits = sum(1 for r in results if r.get('cache_hit', False))
        self_critic_used = sum(1 for r in results if r.get('self_critic_used', False))
        
        mean_overall = sum(r.get('overall_score', 0) for r in results) / len(results) if results else 0
        
        print("\n" + "="*80)
        print("🎉 ULTIMATE PIPELINE COMPLETE!")
        print("="*80)
        print(f"\n📊 FINAL RESULTS SUMMARY:")
        print(f"   ┌────────────────────────────────────────────────────┐")
        print(f"   │ METRIC                     VALUE                  │")
        print(f"   ├────────────────────────────────────────────────────┤")
        print(f"   │ Total Requirements:        {len(results)}                       │")
        print(f"   │ Valid (>= 80%):            {valid_count} ({valid_count/len(results)*100:.1f}%)           │")
        print(f"   │ Cache Hits:                {cache_hits} ({cache_hits/len(results)*100:.1f}%)           │")
        print(f"   │ Self-Critic Used:          {self_critic_used} ({self_critic_used/len(results)*100:.1f}%)           │")
        print(f"   ├────────────────────────────────────────────────────┤")
        print(f"   │ Mean Overall Score:        {mean_overall:.3f}                       │")
        print(f"   ├────────────────────────────────────────────────────┤")
        print(f"   │ Total Time:                {total_time:.1f}s ({total_time/60:.1f} min)   │")
        print(f"   └────────────────────────────────────────────────────┘")
        
        cache_stats = cache.get_stats()
        print(f"\n📊 CACHE STATISTICS:")
        print(f"   Hits: {cache_stats['hits']} | Misses: {cache_stats['misses']} | Hit Rate: {cache_stats['hit_rate']*100:.1f}%")
        
        validator_stats = ultimate_validator.get_stats()
        print(f"\n📊 VALIDATOR STATISTICS:")
        print(f"   Total: {validator_stats['total_validations']}")
        print(f"   Batfish Success: {validator_stats['batfish_success']} ({validator_stats['batfish_success']/max(1, validator_stats['total_validations'])*100:.1f}%)")
        print(f"   Local Success: {validator_stats['local_success']} ({validator_stats['local_success']/max(1, validator_stats['total_validations'])*100:.1f}%)")
        print(f"   Avg Time: {validator_stats['average_time']:.2f}s")
    else:
        print("\n" + "="*80)
        print("⚠ No results to display")
        print("="*80)
    
    print(f"\n📁 Output: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()