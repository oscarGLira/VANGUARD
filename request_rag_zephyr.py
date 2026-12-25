import os
import sys
import time
import glob
import pandas as pd
import ollama
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import warnings
import re
warnings.filterwarnings('ignore')

# ==================== CONFIG ====================
REQUIREMENTS_DIR = "requirements"
RESULTS_FILE = "rag_enhanced_results.csv"
RAG_DATASET = "generated_data.csv"
TOP_K = 3
MODEL_NAME = "zephyr-finetuned:latest"
CHECKPOINT_FILE = "last_processed.txt"  # Simple checkpoint file

# Initialize embedding model
EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')

class RAGSystem:
    def __init__(self, dataset_path):
        """Initialize RAG system with vector database"""
        print("Initializing RAG system...")
        
        # Load knowledge base - it's COMMA separated, not tab!
        self.knowledge_df = pd.read_csv(dataset_path, sep=',', encoding='utf-8', quotechar='"')
        
        # Clean column names
        self.knowledge_df.columns = self.knowledge_df.columns.str.strip()
        
        print(f"Dataset columns found: {self.knowledge_df.columns.tolist()}")
        print(f"Loaded {len(self.knowledge_df)} examples from knowledge base")
        
        # Show sample
        print("\nSample from dataset:")
        print(self.knowledge_df[['requirement', 'goal']].head(3))
        
        # Check if required columns exist
        required_cols = ['requirement', 'goal', 'configuration']
        missing_cols = [col for col in required_cols if col not in self.knowledge_df.columns]
        
        if missing_cols:
            print(f"ERROR: Missing required columns: {missing_cols}")
            print("Please check your dataset structure.")
            sys.exit(1)
        
        # Clean configuration field - remove extra newlines and quotes
        self.knowledge_df['configuration'] = self.knowledge_df['configuration'].apply(self._clean_configuration)
        
        # Create embeddings for retrieval
        self._create_vector_database()
    
    def _clean_configuration(self, config):
        """Clean configuration field by removing escaped newlines"""
        if pd.isna(config):
            return ""
        
        # Replace escaped newlines with actual newlines
        config = str(config).replace('\\n', '\n')
        
        # Remove extra quotes
        config = config.strip('"')
        
        return config
    
    def _create_vector_database(self):
        """Create FAISS vector database for semantic search"""
        print("Creating vector database...")
        
        # Fill NaN values
        self.knowledge_df['requirement'] = self.knowledge_df['requirement'].fillna('')
        self.knowledge_df['goal'] = self.knowledge_df['goal'].fillna('')
        self.knowledge_df['configuration'] = self.knowledge_df['configuration'].fillna('')
        
        # Combine relevant fields for better retrieval
        self.knowledge_df['retrieval_text'] = (
            "Requirement: " + self.knowledge_df['requirement'] + 
            "\nGoal: " + self.knowledge_df['goal'] + 
            "\nConfiguration: " + self.knowledge_df['configuration'].str[:500]  # Limit to avoid too long texts
        )
        
        # Generate embeddings
        texts = self.knowledge_df['retrieval_text'].tolist()
        print(f"Generating embeddings for {len(texts)} texts...")
        self.embeddings = EMBEDDING_MODEL.encode(texts, show_progress_bar=True, batch_size=32)
        
        # Create FAISS index
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings.astype('float32'))
        
        print(f"✓ Created vector database with {len(self.embeddings)} embeddings")
    
    def retrieve_similar_examples(self, query, k=TOP_K):
        """Retrieve most similar examples using semantic search"""
        query_embedding = EMBEDDING_MODEL.encode([query])
        distances, indices = self.index.search(query_embedding.astype('float32'), k)
        
        retrieved_examples = []
        for idx in indices[0]:
            example = self.knowledge_df.iloc[idx]
            # Calculate similarity score (1 = perfect, 0 = no similarity)
            dist = distances[0][list(indices[0]).index(idx)]
            similarity_score = max(0, 1 - (dist / 2))  # Normalize distance to 0-1 range
            
            retrieved_examples.append({
                'requirement': example['requirement'],
                'goal': example['goal'],
                'configuration': example['configuration'],
                'similarity_score': similarity_score
            })
        
        return retrieved_examples
    
    def format_retrieved_examples(self, examples):
        """Format retrieved examples for prompt context"""
        formatted = []
        for i, ex in enumerate(examples, 1):
            # Clean and format configuration
            config_clean = ex['configuration'].replace('\\n', '\n')
            
            # Extract device name (first line before ~~~)
            lines = config_clean.split('\n')
            device_name = ""
            commands = []
            in_config_block = False
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if '~~~' in line:
                    in_config_block = not in_config_block
                elif not in_config_block and not device_name:
                    device_name = line
                elif in_config_block and line and not line.startswith('~~~'):
                    commands.append(line)
            
            # Limit to 5 commands for preview
            config_preview = "\n".join([f"- {cmd}" for cmd in commands[:5]])
            if len(commands) > 5:
                config_preview += f"\n... (and {len(commands) - 5} more commands)"
            
            formatted.append(
                f"Example {i} (Similarity: {ex['similarity_score']:.2f}):\n"
                f"Requirement: {ex['requirement']}\n"
                f"Goal: {ex['goal']}\n"
                f"Device: {device_name}\n"
                f"Configuration Commands:\n{config_preview}"
            )
        
        return "\n\n".join(formatted)

# ==================== CHECKPOINT FUNCTIONS ====================
def get_last_processed():
    """Read last processed row number from checkpoint file"""
    try:
        with open(CHECKPOINT_FILE, 'r') as f:
            last_row = int(f.read().strip())
            print(f"✓ Found checkpoint: Last processed row = {last_row}")
            return last_row
    except FileNotFoundError:
        print("✗ No checkpoint file found. Starting from beginning.")
        return 0
    except Exception as e:
        print(f"✗ Error reading checkpoint: {e}. Starting from beginning.")
        return 0

def save_checkpoint(row_number):
    """Save current row number to checkpoint file"""
    try:
        with open(CHECKPOINT_FILE, 'w') as f:
            f.write(str(row_number))
        # Optional: print progress
        print(f"  ✓ Checkpoint saved: row {row_number + 1}")
    except Exception as e:
        print(f"✗ Error saving checkpoint: {e}")

# Initialize RAG system
print("\n" + "="*80)
rag_system = RAGSystem(RAG_DATASET)

# ==================== PROMPTS WITH RAG ====================
def get_classifier_prompt():
    return """You are a network administrator. Classify the network requirement into one of these categories:
    - CP: Configuration Properties (interface settings, IP addressing, basic config)
    - RP: Routing Protocol (OSPF, BGP, EIGRP, static routing)
    - ACL: Access Control List (security policies, filtering)
    - TN: Tunnels (VPN, GRE, IPsec)
    
    Return only the acronym (CP, RP, ACL, or TN)."""

def get_goal_decomposition_prompt(requirement):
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

def get_rag_config_prompt(requirement, steps, retrieved_examples):
    examples_text = rag_system.format_retrieved_examples(retrieved_examples)
    
    return f"""You are a Cisco network configuration expert. Use the following similar configurations as reference patterns to generate accurate configuration for the new requirement.

REFERENCE EXAMPLES (use these patterns but adapt to current requirement):
{examples_text}

NEW REQUIREMENT TO CONFIGURE:
{requirement}

ANALYSIS STEPS (for reference):
{steps}

INSTRUCTIONS:
1. ANALYZE the requirement carefully
2. STUDY the reference examples for patterns and syntax
3. ADAPT the patterns to fit the new requirement
4. GENERATE complete Cisco IOS configuration
5. Use proper Cisco IOS syntax and commands
6. Include all necessary commands for full implementation

OUTPUT FORMAT (STRICT):
Device1
~~~
[Complete Cisco IOS configuration commands]
~~~

Do not include explanations, only configuration commands."""

# ==================== MODEL INTERACTION ====================
def call_zephyr_model(prompt, system_prompt=None, max_retries=3):
    """Call the Zephyr model with retry logic"""
    for attempt in range(max_retries):
        try:
            messages = []
            
            if system_prompt:
                messages.append({'role': 'system', 'content': system_prompt})
            
            messages.append({'role': 'user', 'content': prompt})
            
            response = ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                options={
                    'temperature': 0.2,
                    'top_p': 0.9,
                    'num_predict': 1024
                }
            )
            
            return response['message']['content'].strip()
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(2)
            else:
                print(f"All {max_retries} attempts failed: {e}")
                return f"Error: {str(e)}"
    
    return "Error: Failed to get response"

# ==================== PROCESSING PIPELINE ====================
def process_requirement_with_rag(requirement):
    """Process requirement using RAG-enhanced pipeline"""
    
    results = {
        'Requirement': requirement,
        'Requirement Type': '',
        'Type time': 0,
        'Requirement Steps': '',
        'Steps Time': 0,
        'Retrieved Examples Count': 0,
        'LLM Config Agent': 'Zephyr-RAG',
        'LLM Configuration Answer': '',
        'Configuration Time': 0,
        'Total Time': 0
    }
    
    total_start_time = time.time()
    
    print(f"\n{'='*80}")
    print(f"PROCESSING: {requirement[:80]}...")
    print('='*80)
    
    # Step 1: Classify requirement
    print("\n1. Classifying requirement type...")
    start_time = time.time()
    requirement_type = call_zephyr_model(
        f"Classify this network requirement: {requirement}",
        system_prompt=get_classifier_prompt()
    )
    results['Requirement Type'] = requirement_type
    results['Type time'] = round(time.time() - start_time, 2)
    print(f"   ✓ Type: {requirement_type} ({results['Type time']}s)")
    
    # Step 2: Decompose into steps
    print("\n2. Decomposing requirement into steps...")
    start_time = time.time()
    steps = call_zephyr_model(
        requirement,
        system_prompt=get_goal_decomposition_prompt(requirement)
    )
    results['Requirement Steps'] = steps
    results['Steps Time'] = round(time.time() - start_time, 2)
    print(f"   ✓ Steps generated ({results['Steps Time']}s)")
    
    # Step 3: Retrieve similar examples (RAG)
    print("\n3. Retrieving similar configurations from knowledge base...")
    start_time = time.time()
    retrieved_examples = rag_system.retrieve_similar_examples(requirement)
    results['Retrieved Examples Count'] = len(retrieved_examples)
    retrieval_time = round(time.time() - start_time, 2)
    print(f"   ✓ Retrieved {len(retrieved_examples)} examples ({retrieval_time}s)")
    
    # Display retrieved examples
    for i, ex in enumerate(retrieved_examples, 1):
        req_preview = ex['requirement']
        if len(req_preview) > 50:
            req_preview = req_preview[:47] + "..."
        print(f"   Example {i}: {req_preview} (similarity: {ex['similarity_score']:.3f})")
    
    # Step 4: Generate configuration with RAG context
    print("\n4. Generating configuration with RAG context...")
    start_time = time.time()
    
    config_prompt = get_rag_config_prompt(requirement, steps, retrieved_examples)
    configuration = call_zephyr_model(
        config_prompt,
        system_prompt="You are a Cisco network configuration expert. Generate accurate configurations using reference examples."
    )
    
    results['LLM Configuration Answer'] = configuration
    results['Configuration Time'] = round(time.time() - start_time, 2)
    results['Total Time'] = round(time.time() - total_start_time, 2)
    
    print(f"   ✓ Configuration generated ({results['Configuration Time']}s)")
    print(f"   ✓ Total processing time: {results['Total Time']}s")
    
    return results

# ==================== DATASET FUNCTIONS ====================
def combine_datasets(directory):
    """Combine all CSV files from directory"""
    combined_data = pd.DataFrame()
    csv_files = glob.glob(os.path.join(directory, "*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {directory}")
        return pd.DataFrame()
    
    for file_path in csv_files:
        try:
            # Try different separators
            for sep in [',', '\t', ';']:
                try:
                    data = pd.read_csv(file_path, sep=sep, encoding='utf-8', quotechar='"')
                    if len(data.columns) > 1:  # Good separation
                        combined_data = pd.concat([combined_data, data], ignore_index=True)
                        break
                except:
                    continue
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
    
    return combined_data

def append_to_csv(filename, row_data):
    """Append results to CSV"""
    file_exists = os.path.isfile(filename)
    df = pd.DataFrame([row_data])
    
    # Ensure columns in correct order
    columns_order = [
        'Requirement', 'Requirement Type', 'Type time', 
        'Requirement Steps', 'Steps Time', 'Retrieved Examples Count',
        'LLM Config Agent', 'LLM Configuration Answer', 'Configuration Time',
        'Total Time'
    ]
    
    # Reorder columns
    existing_cols = [col for col in columns_order if col in df.columns]
    df = df[existing_cols]
    
    df.to_csv(filename, sep=',', mode='a', header=not file_exists, index=False, quotechar='"')

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    print("\n" + "="*80)
    print("RAG-ENHANCED CISCO CONFIGURATION GENERATOR")
    print("="*80)
    
    # ==================== RESUME CHECK ====================
    # Get last processed row from checkpoint
    start_from_row = get_last_processed()
    print(f"\nWill start processing from row: {start_from_row + 1}")
    
    # Load requirements
    print(f"\nLoading requirements from '{REQUIREMENTS_DIR}'...")
    requirements_df = combine_datasets(REQUIREMENTS_DIR)
    
    if requirements_df.empty:
        print(f"No requirements found in {REQUIREMENTS_DIR}")
        sys.exit(1)
    
    # Clean column names
    requirements_df.columns = requirements_df.columns.str.strip()
    
    # Try to find requirement column
    req_column = None
    for col in requirements_df.columns:
        if 'requirement' in col.lower() or 'text' in col.lower() or 'query' in col.lower():
            req_column = col
            break
    
    if not req_column and len(requirements_df.columns) > 0:
        req_column = requirements_df.columns[0]
        print(f"Note: Using '{req_column}' as requirement column")
    
    if not req_column:
        print("ERROR: Could not find requirement column in input data")
        sys.exit(1)
    
    total_rows = len(requirements_df)
    print(f"✓ Loaded {total_rows} total requirements")
    
    # Check if we need to skip rows
    if start_from_row >= total_rows:
        print(f"\n⚠️  Checkpoint says row {start_from_row} was processed, but only {total_rows} rows exist.")
        print("  All requirements appear to be already processed.")
        sys.exit(0)
    
    if start_from_row > 0:
        remaining = total_rows - start_from_row
        print(f"✓ Skipping {start_from_row} already processed rows")
        print(f"✓ {remaining} rows remaining to process")
    
    print("\n" + "="*80)
    print("STARTING PROCESSING PIPELINE")
    print("="*80)
    
    processed_in_this_session = 0
    
    for idx, row in requirements_df.iterrows():
        # Skip already processed rows
        if idx < start_from_row:
            continue
        
        requirement = str(row[req_column]).strip()
        if not requirement or requirement.lower() in ['nan', 'null', 'none']:
            # Still save checkpoint for empty rows
            save_checkpoint(idx)
            continue
        
        processed_in_this_session += 1
        current_row = idx + 1  # Convert to 1-based for display
        
        print(f"\n\n[Row {current_row}/{total_rows}] - Session: {processed_in_this_session} processed")
        print(f"Requirement: {requirement[:100]}...")
        
        try:
            # Process with RAG
            results = process_requirement_with_rag(requirement)
            
            # Save results to CSV
            append_to_csv(RESULTS_FILE, results)
            
            # Save checkpoint after each successful processing
            save_checkpoint(idx)
            
            # Show preview of configuration
            config_preview = results['LLM Configuration Answer']
            if '~~~' in config_preview:
                parts = config_preview.split('~~~')
                if len(parts) > 1:
                    config_commands = parts[1]
                    lines = [line for line in config_commands.strip().split('\n') if line.strip()]
                    line_count = len(lines)
                    if line_count > 0:
                        print(f"\nGenerated Configuration Preview:")
                        for line in lines[:3]:  # Show only 3 lines for brevity
                            print(f"  {line}")
                        if line_count > 3:
                            print(f"  ... and {line_count - 3} more lines")
            
            # Small delay to prevent rate limiting
            time.sleep(1)
            
        except Exception as e:
            print(f"\n❌ ERROR at row {current_row}: {e}")
            # Save error result but still save checkpoint
            error_result = {
                'Requirement': requirement,
                'Requirement Type': 'ERROR',
                'Type time': 0,
                'Requirement Steps': f"Error: {str(e)}",
                'Steps Time': 0,
                'Retrieved Examples Count': 0,
                'LLM Config Agent': 'Zephyr-RAG',
                'LLM Configuration Answer': f"Error: {str(e)}",
                'Configuration Time': 0,
                'Total Time': 0
            }
            append_to_csv(RESULTS_FILE, error_result)
            save_checkpoint(idx)  # Still save checkpoint even on error
    
    print("\n" + "="*80)
    print("PROCESSING COMPLETE")
    print("="*80)
    print(f"Results saved to: {RESULTS_FILE}")
    print(f"Checkpoint saved to: {CHECKPOINT_FILE}")
    print(f"Total rows in dataset: {total_rows}")
    print(f"Processed in this session: {processed_in_this_session}")
    print(f"RAG knowledge base used: {len(rag_system.knowledge_df)} examples")
    
    # Final checkpoint message
    last_row = get_last_processed()
    if last_row >= total_rows:
        print("\n✅ ALL ROWS PROCESSED!")
        print("To start over, delete or reset the checkpoint file.")
    else:
        print(f"\n⏸️  Processing paused at row {last_row + 1}")
        print("Run the script again to continue.")