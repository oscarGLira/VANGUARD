"""
VERIFICATION-FIRST PIPELINE - USING ZEPHYR-FINETUNED
With Checkpoint System - Resume from where you left off
"""

import os
import sys
import time
import glob
import json
import pandas as pd
from datetime import datetime
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

from rag_enhanced_system import EnhancedRAGSystem
from verification_rag import VerificationFirstRAG, check_ollama_available
from cisco_validator import ValidationResult

REQUIREMENTS_DIR = "requirements"
OUTPUT_FILE = "verification_results.csv"
RAG_DATASET = "generated_data_improved2.csv"
MAX_REPAIR_ATTEMPTS = 3
MIN_SCORE = 0.95
CHECKPOINT_FILE = "checkpoint.json"

def load_requirements(directory: str) -> List[str]:
    """Load requirements from directory"""
    requirements = []
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        create_sample_requirements(directory)
        return load_requirements(directory)
    
    for file in glob.glob(os.path.join(directory, "*.csv")):
        try:
            df = pd.read_csv(file, encoding='utf-8')
            req_col = None
            for col in df.columns:
                if 'requirement' in col.lower() or 'text' in col.lower() or 'query' in col.lower():
                    req_col = col
                    break
            if not req_col:
                req_col = df.columns[0]
            
            for _, row in df.iterrows():
                req = str(row[req_col]).strip()
                if req and req.lower() not in ['nan', 'null', '']:
                    requirements.append(req)
            print(f"✓ Loaded {len(df)} requirements from {os.path.basename(file)}")
        except Exception as e:
            print(f"⚠ Error loading {file}: {e}")
    
    return requirements

def create_sample_requirements(directory: str):
    """Create sample requirement files for testing"""
    sample = [
        "Configure ACL 100 to permit HTTP traffic from any to any",
        "Configure OSPF on router with network 10.0.0.0/24 in area 0",
        "Configure static route to 192.168.1.0/24 via 10.0.0.1",
        "Configure VLAN 10 with name SALES",
        "Configure interface GigabitEthernet0/0 with IP 192.168.1.1/24"
    ]
    df = pd.DataFrame({'requirement': sample})
    df.to_csv(os.path.join(directory, "sample.csv"), index=False)
    print(f"✓ Created sample requirements")

def load_checkpoint() -> Dict:
    """Load checkpoint file"""
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                checkpoint = json.load(f)
                print(f"✓ Loaded checkpoint from {CHECKPOINT_FILE}")
                print(f"   Last processed index: {checkpoint.get('last_index', -1)}")
                print(f"   Requirements completed: {checkpoint.get('completed_count', 0)}")
                print(f"   Last timestamp: {checkpoint.get('timestamp', 'Unknown')}")
                return checkpoint
        except Exception as e:
            print(f"⚠ Error loading checkpoint: {e}")
            return {'last_index': -1, 'completed_count': 0, 'results': []}
    else:
        print("ℹ No checkpoint found. Starting from beginning.")
        return {'last_index': -1, 'completed_count': 0, 'results': []}

def save_checkpoint(checkpoint: Dict):
    """Save checkpoint file"""
    try:
        checkpoint['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, indent=2)
        print(f"   💾 Checkpoint saved (Index: {checkpoint['last_index']}, Completed: {checkpoint['completed_count']})")
    except Exception as e:
        print(f"⚠ Error saving checkpoint: {e}")

def load_existing_results(filename: str) -> List[Dict]:
    """Load existing results from CSV"""
    if os.path.exists(filename):
        try:
            df = pd.read_csv(filename, encoding='utf-8-sig')
            return df.to_dict('records')
        except Exception as e:
            print(f"⚠ Error loading existing results: {e}")
            return []
    return []

def evaluate_results(results: List[Dict]) -> Dict:
    """Evaluate results against requirements"""
    if not results:
        return {
            'total': 0, 
            'valid': 0, 
            'coverage_ok': 0, 
            'syntax_ok': 0, 
            'format_ok': 0, 
            'valid_rate': 0, 
            'coverage_rate': 0, 
            'syntax_rate': 0, 
            'format_rate': 0, 
            'mean_score': 0, 
            'mean_time': 0,
            'llm_success': 0, 
            'timeouts': 0,
            'mean_syntax': 0,
            'mean_format': 0,
            'mean_semantic': 0
        }
    
    total = len(results)
    valid = sum(1 for r in results if r['overall_score'] >= MIN_SCORE)
    coverage_ok = sum(1 for r in results if r['coverage'] >= 0.9)
    syntax_ok = sum(1 for r in results if r['validation'] and r['validation'].syntax_score >= 0.9)
    format_ok = sum(1 for r in results if r['validation'] and r['validation'].format_score >= 0.9)
    
    llm_success = sum(1 for r in results if r.get('used_llm', False) and len(r.get('commands', [])) >= 2)
    timeouts = sum(1 for r in results if r.get('timeout', False))
    
    return {
        'total': total, 
        'valid': valid, 
        'coverage_ok': coverage_ok,
        'syntax_ok': syntax_ok, 
        'format_ok': format_ok,
        'valid_rate': valid/total if total>0 else 0,
        'coverage_rate': coverage_ok/total if total>0 else 0,
        'syntax_rate': syntax_ok/total if total>0 else 0,
        'format_rate': format_ok/total if total>0 else 0,
        'mean_score': sum(r['overall_score'] for r in results)/total if total>0 else 0,
        'mean_time': sum(r['time'] for r in results)/total if total>0 else 0,
        'mean_attempts': sum(r['attempts'] for r in results)/total if total>0 else 0,
        'llm_success': llm_success,
        'timeouts': timeouts,
        'mean_syntax': sum(r['validation'].syntax_score for r in results if r['validation'])/total if total>0 else 0,
        'mean_format': sum(r['validation'].format_score for r in results if r['validation'])/total if total>0 else 0,
        'mean_semantic': sum(r['validation'].semantic_score for r in results if r['validation'])/total if total>0 else 0,
        'mean_coverage': sum(r['coverage'] for r in results)/total if total>0 else 0
    }

def save_results(results: List[Dict], evaluation: Dict, filename: str):
    """Save results to CSV with all requested parameters"""
    rows = []
    for r in results:
        # Extract validation metrics
        validation = r.get('validation')
        if validation:
            syntax_score = validation.syntax_score
            format_score = validation.format_score
            semantic_score = validation.semantic_score
            is_valid = validation.is_valid
            errors = len(validation.errors)
            warnings = len(validation.warnings)
        else:
            syntax_score = 0.0
            format_score = 0.0
            semantic_score = 0.0
            is_valid = False
            errors = 0
            warnings = 0
        
        rows.append({
            'Requirement': r['requirement'],
            'Requirement Type': r.get('type', ''),
            'Intent': r.get('intent', {}).get('type', '') if isinstance(r.get('intent'), dict) else '',
            'Used LLM': r.get('used_llm', False),
            'LLM Success': len(r.get('commands', [])) >= 2 if r.get('used_llm', False) else False,
            'Coverage': r['coverage'],
            'Overall Score': r['overall_score'],
            'Syntax Score': syntax_score,
            'Format Score': format_score,
            'Semantic Score': semantic_score,
            'Errors': errors,
            'Warnings': warnings,
            'Attempts': r['attempts'],
            'Total Time': r['time'],
            'Is Valid': r['overall_score'] >= MIN_SCORE,
            'Generated Configuration': r['final_config'],
            'Commands': '; '.join(r['commands'][:15]) if r.get('commands') else '',
            'Timestamp': r.get('timestamp', datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        })
    
    df = pd.DataFrame(rows)
    
    # Reorder columns
    column_order = [
        'Requirement', 'Requirement Type', 'Intent', 'Used LLM', 'LLM Success',
        'Coverage', 'Overall Score', 'Syntax Score', 'Format Score', 'Semantic Score',
        'Errors', 'Warnings', 'Attempts', 'Total Time', 'Is Valid',
        'Generated Configuration', 'Commands', 'Timestamp'
    ]
    
    existing_columns = [col for col in column_order if col in df.columns]
    df = df[existing_columns]
    
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"✓ Results saved to {filename}")
    print(f"   Columns: {len(df.columns)}")
    print(f"   Rows: {len(df)}")
    
    # Save summary
    summary_file = filename.replace('.csv', '_summary.txt')
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("VERIFICATION-FIRST RAG RESULTS\n")
        f.write("Model: zephyr-finetuned\n")
        f.write("="*80 + "\n\n")
        f.write(f"Total Requirements: {evaluation['total']}\n")
        f.write(f"LLM Success: {evaluation['llm_success']} ({evaluation['llm_success']/evaluation['total']*100:.1f}%)\n")
        f.write(f"Timeouts: {evaluation['timeouts']} ({evaluation['timeouts']/evaluation['total']*100:.1f}%)\n")
        f.write(f"Valid (>= {MIN_SCORE}): {evaluation['valid']} ({evaluation['valid_rate']*100:.1f}%)\n")
        f.write(f"Coverage OK: {evaluation['coverage_ok']} ({evaluation['coverage_rate']*100:.1f}%)\n")
        f.write(f"Syntax OK: {evaluation['syntax_ok']} ({evaluation['syntax_rate']*100:.1f}%)\n")
        f.write(f"Format OK: {evaluation['format_ok']} ({evaluation['format_rate']*100:.1f}%)\n")
        f.write(f"\nMean Scores:\n")
        f.write(f"  Overall:  {evaluation['mean_score']:.3f}\n")
        f.write(f"  Syntax:   {evaluation['mean_syntax']:.3f}\n")
        f.write(f"  Format:   {evaluation['mean_format']:.3f}\n")
        f.write(f"  Semantic: {evaluation['mean_semantic']:.3f}\n")
        f.write(f"  Coverage: {evaluation['mean_coverage']:.3f}\n")
        f.write(f"\nMean Time: {evaluation['mean_time']:.2f}s\n")
        f.write(f"Mean Attempts: {evaluation['mean_attempts']:.1f}\n")
        f.write("\n" + "="*80 + "\n")
    
    print(f"✓ Summary saved to {summary_file}")

def process_requirement(vf_rag, req: str, index: int, total: int, checkpoint: Dict, results: List) -> Dict:
    """Process a single requirement and save checkpoint"""
    print(f"\n  [{index+1}/{total}] {req[:60]}...")
    
    try:
        # Generate configuration
        result = vf_rag.generate_verified_config(req)
        result['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        results.append(result)
        
        # Extract all metrics from validation
        validation = result.get('validation')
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
        
        overall_ok = "✅" if result['overall_score'] >= MIN_SCORE else "❌"
        coverage_ok = "✅" if result['coverage'] >= 0.9 else "❌"
        
        # Display ALL metrics with nice formatting
        print(f"    ┌──────────────────────────────────────────────┐")
        print(f"    │ 📊 METRICS                                    │")
        print(f"    ├──────────────────────────────────────────────┤")
        print(f"    │ Overall Score:  {result['overall_score']:.3f}     {overall_ok}  │")
        print(f"    │ Syntax Score:   {syntax_score:.3f}     {syntax_ok}  │")
        print(f"    │ Format Score:   {format_score:.3f}     {format_ok}  │")
        print(f"    │ Semantic Score: {semantic_score:.3f}     {semantic_ok}  │")
        print(f"    │ Coverage:       {result['coverage']:.3f}     {coverage_ok}  │")
        print(f"    ├──────────────────────────────────────────────┤")
        print(f"    │ Valid:          {is_valid}                              │")
        print(f"    │ Errors:         {errors}                               │")
        print(f"    │ Warnings:       {warnings}                               │")
        print(f"    │ Commands:       {len(result['commands'])}                               │")
        print(f"    │ Time:           {result['time']:.1f}s                           │")
        print(f"    │ Used LLM:       {result.get('used_llm', False)}                              │")
        print(f"    └──────────────────────────────────────────────┘")
        
        # Show command preview
        if result['commands']:
            print(f"    📝 Commands preview:")
            for cmd in result['commands'][:3]:
                print(f"      • {cmd}")
            if len(result['commands']) > 3:
                print(f"      ... and {len(result['commands']) - 3} more")
        
        # Show validation errors if any
        if validation and validation.errors:
            print(f"    ⚠ Validation Errors:")
            for err in validation.errors[:3]:
                print(f"      • Line {err.line}: {err.message}")
            if len(validation.errors) > 3:
                print(f"      ... and {len(validation.errors) - 3} more")
        
        # Update checkpoint
        checkpoint['last_index'] = index
        checkpoint['completed_count'] = len(results)
        checkpoint['results'] = results
        save_checkpoint(checkpoint)
        
        return result
        
    except KeyboardInterrupt:
        print(f"\n   ⚠ Keyboard interrupt detected! Saving checkpoint...")
        checkpoint['last_index'] = index - 1
        checkpoint['completed_count'] = len(results)
        checkpoint['results'] = results
        save_checkpoint(checkpoint)
        print(f"   ✓ Checkpoint saved. Run the script again to continue from index {index}")
        sys.exit(0)
    except Exception as e:
        print(f"    ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        # Save checkpoint on error
        checkpoint['last_index'] = index
        checkpoint['completed_count'] = len(results)
        checkpoint['results'] = results
        save_checkpoint(checkpoint)
        return None

def run_pipeline():
    """Run the complete verification-first pipeline with checkpoint support"""
    
    print("\n" + "="*80)
    print("VERIFICATION-FIRST CISCO CONFIGURATION GENERATOR")
    print("Using: zephyr-finetuned")
    print("With Checkpoint System - Resume from where you left off")
    print("="*80)
    
    start_time = time.time()
    
    # Verify Ollama
    print("\n[0] Checking Ollama...")
    if not check_ollama_available():
        print("❌ Ollama not available or model not found.")
        print("   Run: ollama pull zephyr-finetuned:latest")
        sys.exit(1)
    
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
    existing_results = checkpoint.get('results', [])
    last_index = checkpoint.get('last_index', -1)
    
    # If we have existing results, display progress
    if existing_results:
        print(f"   📊 Existing results: {len(existing_results)} requirements completed")
        print(f"   📍 Resume from index: {last_index + 1}")
        print(f"   📝 Requirements remaining: {len(requirements) - len(existing_results)}")
        
        # Ask user if they want to continue from checkpoint
        if len(existing_results) < len(requirements):
            print(f"\n   ℹ Continuing from where you left off...")
        else:
            print(f"\n   ✅ All requirements already processed!")
            print(f"   📁 Results saved in {OUTPUT_FILE}")
            # Evaluate and show summary
            evaluation = evaluate_results(existing_results)
            print("\n" + "="*80)
            print("📊 SUMMARY OF EXISTING RESULTS")
            print("="*80)
            print(f"   Total: {evaluation['total']}")
            print(f"   Valid (>= {MIN_SCORE}): {evaluation['valid']} ({evaluation['valid_rate']*100:.1f}%)")
            print(f"   Mean Score: {evaluation['mean_score']:.3f}")
            print("="*80)
            return
    else:
        print(f"   ℹ Starting from beginning (0/{len(requirements)})")
        existing_results = []
        last_index = -1
    
    # Step 3: Initialize RAG system
    print(f"\n[3] Initializing RAG system with '{RAG_DATASET}'...")
    rag_system = EnhancedRAGSystem(RAG_DATASET)
    
    # Step 4: Initialize verification-first system
    print(f"\n[4] Initializing Verification-First RAG...")
    vf_rag = VerificationFirstRAG(
        rag_system,
        max_repair_attempts=MAX_REPAIR_ATTEMPTS,
        min_score=MIN_SCORE
    )
    
    # Step 5: Process requirements from checkpoint
    total_requirements = len(requirements)
    completed_count = len(existing_results)
    remaining_count = total_requirements - completed_count
    
    print(f"\n[5] Processing {remaining_count} remaining requirements...")
    print(f"   ✅ Completed: {completed_count}/{total_requirements}")
    print(f"   ⏳ Remaining: {remaining_count}")
    print(f"   ⚠ Each requirement takes 2-3 minutes")
    print(f"   ⏱ Estimated time: {remaining_count * 2.5:.1f} minutes")
    
    results = existing_results.copy()
    
    for i in range(last_index + 1, total_requirements):
        req = requirements[i]
        result = process_requirement(vf_rag, req, i, total_requirements, checkpoint, results)
        if result:
            # Save results after each requirement
            evaluation = evaluate_results(results)
            save_results(results, evaluation, OUTPUT_FILE)
    
    # Step 6: Final evaluation
    print(f"\n[6] Evaluating final results...")
    evaluation = evaluate_results(results)
    
    # Step 7: Save final results
    print(f"\n[7] Saving final results...")
    save_results(results, evaluation, OUTPUT_FILE)
    
    # Clean up checkpoint when done
    if os.path.exists(CHECKPOINT_FILE) and len(results) == total_requirements:
        os.remove(CHECKPOINT_FILE)
        print(f"   🗑 Checkpoint file removed (all requirements processed)")
    
    # Step 8: Print summary
    total_time = time.time() - start_time
    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETE!")
    print("="*80)
    print(f"\n📊 FINAL RESULTS SUMMARY:")
    print(f"   ┌─────────────────────────────────────────────┐")
    print(f"   │ Total Requirements:  {evaluation['total']}                           │")
    print(f"   │ LLM Success:         {evaluation['llm_success']} ({evaluation['llm_success']/evaluation['total']*100:.1f}%)        │")
    print(f"   │ Timeouts:            {evaluation['timeouts']} ({evaluation['timeouts']/evaluation['total']*100:.1f}%)        │")
    print(f"   ├─────────────────────────────────────────────┤")
    print(f"   │ Valid (>= {MIN_SCORE}):  {evaluation['valid']} ({evaluation['valid_rate']*100:.1f}%)       │")
    print(f"   │ Coverage OK:         {evaluation['coverage_ok']} ({evaluation['coverage_rate']*100:.1f}%)       │")
    print(f"   │ Syntax OK:           {evaluation['syntax_ok']} ({evaluation['syntax_rate']*100:.1f}%)       │")
    print(f"   │ Format OK:           {evaluation['format_ok']} ({evaluation['format_rate']*100:.1f}%)       │")
    print(f"   ├─────────────────────────────────────────────┤")
    print(f"   │ Mean Overall:        {evaluation['mean_score']:.3f}                        │")
    print(f"   │ Mean Syntax:         {evaluation['mean_syntax']:.3f}                        │")
    print(f"   │ Mean Format:         {evaluation['mean_format']:.3f}                        │")
    print(f"   │ Mean Semantic:       {evaluation['mean_semantic']:.3f}                        │")
    print(f"   │ Mean Coverage:       {evaluation['mean_coverage']:.3f}                        │")
    print(f"   ├─────────────────────────────────────────────┤")
    print(f"   │ Mean Time:           {evaluation['mean_time']:.1f}s                        │")
    print(f"   │ Total Time:          {total_time:.1f}s ({total_time/60:.1f} min)   │")
    print(f"   └─────────────────────────────────────────────┘")
    print(f"\n📁 Output files:")
    print(f"   • CSV:     {OUTPUT_FILE}")
    print(f"   • Summary: {OUTPUT_FILE.replace('.csv', '_summary.txt')}")
    if os.path.exists(CHECKPOINT_FILE):
        print(f"   • Checkpoint: {CHECKPOINT_FILE} (remove when done)")
    print("="*80)

if __name__ == "__main__":
    try:
        run_pipeline()
    except KeyboardInterrupt:
        print("\n\n⚠ Pipeline interrupted by user.")
        print("   Checkpoint saved. Run the script again to continue.")
        sys.exit(0)