import pandas as pd
import numpy as np
import json
import re
import ollama
import time
import os
import random
from datetime import datetime

class CiscoConfigDatasetGenerator:
    def __init__(self, progress_file: str = "generation_progress.json"):
        """Initialize the dataset generator. Uses codegemma:7b."""
        self.progress_file = progress_file
        self.model_name = "codegemma:7b"
        self.dataset_file = "generated_data.csv"  # Dataset in root directory
        
        # Load or create progress tracking
        self.progress = self._load_progress()
        
        # Initialize dataset file if it doesn't exist
        self._initialize_dataset()
        
        # Network configuration templates for random generation
        self.config_templates = {
            "routing": [
                "Configure OSPF on {device} with area {area}",
                "Set up EIGRP with ASN {asn} on {device}",
                "Configure BGP with neighbor {neighbor_ip} on {device}",
                "Implement static route to {network} via {next_hop} on {device}",
                "Configure RIP version 2 on {device}"
            ],
            "security": [
                "Create ACL to {action} {protocol} traffic from {source} to {destination} on {device}",
                "Configure NAT overload on {interface} of {device}",
                "Set up IPSec VPN between {device1} and {device2}",
                "Configure port security on {interface} of {device}",
                "Implement DHCP snooping on {device}"
            ],
            "switching": [
                "Configure VLAN {vlan_id} with name {vlan_name} on {device}",
                "Set up trunk between {device1} and {device2}",
                "Configure STP on {device}",
                "Implement EtherChannel on {interface_range} of {device}",
                "Configure VTP with domain {domain} on {device}"
            ],
            "qos": [
                "Configure QoS for voice traffic on {device}",
                "Set up traffic shaping for {interface} of {device}",
                "Implement policing for {protocol} traffic on {device}",
                "Configure CBWFQ on {device}",
                "Set up priority queuing for {application} on {device}"
            ],
            "services": [
                "Configure DHCP pool on {device}",
                "Set up NTP server on {device}",
                "Configure SNMP on {device}",
                "Implement syslog to {server_ip} from {device}",
                "Configure AAA authentication on {device}"
            ]
        }
        
        # Parameter values for randomization
        self.parameters = {
            "device": ["Router", "Switch", "Firewall", "CoreSwitch", "EdgeRouter", "AccessSwitch", 
                      "DistributionSwitch", "BorderRouter", "WANRouter", "LANSwitch"],
            "area": ["0", "1", "10", "20", "50", "100"],
            "asn": ["100", "200", "65001", "65002", "65100"],
            "neighbor_ip": ["10.0.0.1", "192.168.1.1", "172.16.0.1", "203.0.113.1", "198.51.100.1"],
            "network": ["10.1.0.0/16", "192.168.10.0/24", "172.16.20.0/22", "0.0.0.0/0"],
            "next_hop": ["10.0.0.254", "192.168.1.254", "172.16.0.254"],
            "action": ["permit", "deny", "log"],
            "protocol": ["TCP", "UDP", "ICMP", "IP", "HTTP", "HTTPS", "SSH", "Telnet"],
            "source": ["any", "192.168.1.0/24", "10.0.0.0/8", "172.16.0.0/12"],
            "destination": ["any", "192.168.2.0/24", "10.1.0.0/16", "server_pool"],
            "interface": ["GigabitEthernet0/0", "GigabitEthernet0/1", "FastEthernet0/0", 
                         "Serial0/0/0", "Vlan10", "Vlan20"],
            "device1": ["Router1", "Switch1", "HQ_Router"],
            "device2": ["Router2", "Switch2", "Branch_Router"],
            "vlan_id": ["10", "20", "30", "40", "50", "100", "200"],
            "vlan_name": ["DATA", "VOICE", "MANAGEMENT", "GUEST", "SERVER", "DMZ"],
            "interface_range": ["GigabitEthernet0/0-3", "FastEthernet0/1-24"],
            "domain": ["COMPANY", "CORP", "OFFICE", "BRANCH"],
            "server_ip": ["10.0.0.100", "192.168.1.100", "172.16.0.100"],
            "application": ["voice", "video", "critical_data", "management"]
        }
        
        # System prompts for configuration generation
        self.config_generator_prompt = """You are a network automation assistant. Generate a complete Cisco IOS configuration based on the requirement. 

CRITICAL FORMATTING RULES:
1. Each device configuration must follow EXACT format:
DeviceName
~~~
configuration command 1
configuration command 2
configuration command 3
...
configuration command n
~~~

2. DeviceName must be simple like "Router1", "Switch1", "CoreSwitch" - no asterisks, no bold, no special formatting.

3. If multiple devices are needed, format them sequentially:
Router1
~~~
commands for Router1
~~~
Switch1
~~~
commands for Switch1
~~~

4. Only include actual Cisco IOS configuration commands. No explanations, no markdown, no code blocks.

5. Make it realistic and complete for the given requirement."""

    def _initialize_dataset(self):
        """Initialize the dataset CSV file with required columns if it doesn't exist."""
        if not os.path.exists(self.dataset_file):
            df = pd.DataFrame(columns=['requirement', 'goal', 'configuration'])
            df.to_csv(self.dataset_file, index=False)
            print(f"Initialized dataset file: {self.dataset_file}")

    def _load_progress(self):
        """Load generation progress from file."""
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r') as f:
                    return json.load(f)
            except:
                return {"generated_count": 0, "last_requirement_id": 0}
        return {"generated_count": 0, "last_requirement_id": 0}

    def _save_progress(self):
        """Save generation progress to file."""
        with open(self.progress_file, 'w') as f:
            json.dump(self.progress, f, indent=2)

    def generate_random_requirement(self):
        """Generate a random network configuration requirement."""
        # Randomly select configuration type
        config_type = random.choice(list(self.config_templates.keys()))
        template = random.choice(self.config_templates[config_type])
        
        # Fill template with random parameters
        requirement = template
        for param in re.findall(r'\{(\w+)\}', template):
            if param in self.parameters:
                requirement = requirement.replace(f"{{{param}}}", random.choice(self.parameters[param]))
        
        # Add variations to make it more natural
        variations = [
            f"How to {requirement.lower()}?",
            f"Steps to {requirement.lower()}",
            f"Configuration for {requirement}",
            f"Implement {requirement}",
            f"Set up {requirement}"
        ]
        
        final_requirement = random.choice(variations)
        
        # Extract goal from requirement
        goal = self._extract_goal(final_requirement)
        
        return {
            "id": self.progress["last_requirement_id"] + 1,
            "requirement": final_requirement,
            "goal": goal,
            "config_type": config_type,
            "generated_at": datetime.now().isoformat()
        }

    def _extract_goal(self, requirement: str) -> str:
        """Extract the main goal from the requirement."""
        req_lower = requirement.lower()
        
        if any(keyword in req_lower for keyword in ['ospf', 'eigrp', 'bgp', 'rip', 'routing']):
            return "Configure routing protocol"
        elif any(keyword in req_lower for keyword in ['acl', 'access-list', 'firewall', 'security', 'nat']):
            return "Configure security features"
        elif any(keyword in req_lower for keyword in ['vlan', 'trunk', 'stp', 'etherchannel', 'vtp']):
            return "Configure switching features"
        elif any(keyword in req_lower for keyword in ['qos', 'quality of service', 'traffic', 'queue']):
            return "Configure Quality of Service"
        elif any(keyword in req_lower for keyword in ['dhcp', 'ntp', 'snmp', 'syslog', 'aaa']):
            return "Configure network services"
        
        return "Configure network device"

    def _call_model(self, prompt, system_prompt, max_retries=2):
        """Call codegemma:7b model with retry logic."""
        for attempt in range(max_retries):
            try:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    options={
                        "temperature": 0.4 + (attempt * 0.1),
                        "top_p": 0.9,
                        "num_predict": 1024
                    }
                )
                return response['message']['content'].strip()
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2 * (attempt + 1)
                    print(f"Retry {attempt + 1}/{max_retries} in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"Model call failed: {e}")
                    return None
        return None

    def _clean_configuration(self, config_text):
        """Clean the configuration to ensure proper formatting."""
        if not config_text:
            return ""
        
        # Remove any markdown code blocks
        config_text = re.sub(r'```[\w]*', '', config_text)
        
        # Remove any asterisks from device names
        lines = config_text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Clean device names (remove **, *, etc.)
            if '~~~' not in line and not line.startswith(' ') and not line.startswith('\t'):
                # This might be a device name line
                line = re.sub(r'[*_]+', '', line).strip()
            
            cleaned_lines.append(line)
        
        # Ensure proper formatting
        cleaned_config = '\n'.join(cleaned_lines)
        
        # Validate format has at least one device with ~~~
        if '~~~' not in cleaned_config:
            # Try to fix format
            lines = cleaned_config.strip().split('\n')
            if lines:
                # Assume first non-empty line is device name
                device_name = lines[0].strip()
                commands = '\n'.join(lines[1:]) if len(lines) > 1 else "configure terminal"
                cleaned_config = f"{device_name}\n~~~\n{commands}\n~~~"
        
        return cleaned_config

    def generate_configuration(self, requirement_dict):
        """Generate configuration for a requirement."""
        requirement = requirement_dict['requirement']
        goal = requirement_dict['goal']
        
        print(f"\n[{requirement_dict['id']}] Generating configuration...")
        print(f"Requirement: {requirement[:80]}...")
        
        config_start = time.time()
        
        # Create prompt for configuration generation
        config_prompt = f"""Generate a complete Cisco IOS configuration for this requirement:

REQUIREMENT: {requirement}
GOAL: {goal}
CONFIGURATION TYPE: {requirement_dict['config_type']}

IMPORTANT FORMATTING RULES:
1. Use EXACT format for each device:
DeviceName
~~~
configuration command 1
configuration command 2
configuration command 3
...
configuration command n
~~~

2. DeviceName must be simple like "Router1", "Switch1" - no special characters.

3. If multiple devices, format sequentially:
Router1
~~~
commands for Router1
~~~
Switch1
~~~
commands for Switch1
~~~

4. Only include actual Cisco IOS commands. No explanations.

Provide the complete configuration:"""
        
        config = self._call_model(config_prompt, self.config_generator_prompt)
        config_time = round(time.time() - config_start, 2)
        
        if config:
            # Clean the configuration
            config = self._clean_configuration(config)
            print(f"  ✓ Configuration generated in {config_time}s")
            
            # Display a preview
            config_preview = config[:150] + "..." if len(config) > 150 else config
            print(f"  Preview: {config_preview}")
        else:
            config = "Error: Failed to generate configuration"
            print(f"  ✗ Failed to generate configuration")
        
        return config, config_time

    def save_to_dataset(self, requirement_dict, configuration):
        """Save a single requirement to the dataset CSV file."""
        try:
            # Create data row
            data_row = {
                'requirement': requirement_dict['requirement'],
                'goal': requirement_dict['goal'],
                'configuration': configuration
            }
            
            # Append to CSV
            df = pd.DataFrame([data_row])
            
            # Check if file exists and has content
            if os.path.exists(self.dataset_file) and os.path.getsize(self.dataset_file) > 0:
                # Append without header
                df.to_csv(self.dataset_file, mode='a', header=False, index=False)
            else:
                # Write with header
                df.to_csv(self.dataset_file, index=False)
            
            print(f"  ✓ Saved to {self.dataset_file}")
            
            # Update progress
            self.progress["generated_count"] += 1
            self.progress["last_requirement_id"] = requirement_dict['id']
            self._save_progress()
            
            return True
            
        except Exception as e:
            print(f"  ✗ Error saving to dataset: {e}")
            return False

    def generate_batch(self, batch_size=250, resume=True):
        """Generate a batch of requirements with immediate saving to dataset."""
        if resume and self.progress["generated_count"] > 0:
            print(f"Resuming from previous progress. Already generated: {self.progress['generated_count']}")
            remaining = batch_size - self.progress["generated_count"]
            if remaining <= 0:
                print(f"Target of {batch_size} already reached.")
                print(f"Dataset available at: {self.dataset_file}")
                return self.progress["generated_count"]
        else:
            remaining = batch_size
        
        print(f"\nGenerating {remaining} requirements using {self.model_name}...")
        print(f"Dataset will be saved to: {self.dataset_file}")
        print("="*80)
        
        successful_generations = 0
        start_time = time.time()
        
        for i in range(remaining):
            iteration = self.progress["generated_count"] + 1  # Next ID to generate
            
            print(f"\n{'='*60}")
            print(f"GENERATION {iteration}/{batch_size}")
            print(f"{'='*60}")
            
            try:
                # Generate random requirement
                requirement_dict = self.generate_random_requirement()
                requirement_dict["id"] = iteration
                
                # Generate configuration
                configuration, config_time = self.generate_configuration(requirement_dict)
                
                # Save immediately to dataset
                if self.save_to_dataset(requirement_dict, configuration):
                    successful_generations += 1
                
                # Calculate and display ETA
                elapsed = time.time() - start_time
                avg_time = elapsed / (i + 1) if (i + 1) > 0 else 0
                eta_seconds = avg_time * (remaining - i - 1)
                eta_minutes = eta_seconds / 60
                
                print(f"  Progress: {iteration}/{batch_size} | ETA: {eta_minutes:.1f} minutes")
                
                # Save checkpoint every 10 requirements
                if iteration % 10 == 0:
                    print(f"\n  🎯 CHECKPOINT: Saved {iteration} requirements to {self.dataset_file}")
                
                # Random delay to avoid rate limiting
                delay = random.uniform(1.0, 3.0)
                time.sleep(delay)
                
            except KeyboardInterrupt:
                print(f"\n⚠️  Generation interrupted by user.")
                print(f"Progress saved. {self.progress['generated_count']} requirements in {self.dataset_file}")
                raise
                
            except Exception as e:
                print(f"  ✗ Error generating requirement {iteration}: {e}")
                # Save error to progress
                self.progress.setdefault("errors", []).append({
                    "iteration": iteration,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                })
                self._save_progress()
                continue
        
        total_time = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"BATCH GENERATION COMPLETE")
        print(f"{'='*80}")
        print(f"Total generated: {successful_generations}/{batch_size}")
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Average time per requirement: {total_time/successful_generations if successful_generations > 0 else 0:.1f} seconds")
        print(f"\nDataset file: {self.dataset_file}")
        print(f"Progress saved: {self.progress_file}")
        
        # Show dataset info
        if os.path.exists(self.dataset_file):
            df = pd.read_csv(self.dataset_file)
            print(f"\nDataset contains {len(df)} rows")
            if len(df) > 0:
                print("\nSample from dataset:")
                print("-"*40)
                sample = df.iloc[-1]  # Last generated
                print(f"Requirement: {sample['requirement'][:80]}...")
                print(f"Goal: {sample['goal']}")
                config_preview = sample['configuration'][:100] + "..." if len(sample['configuration']) > 100 else sample['configuration']
                print(f"Configuration preview: {config_preview}")
        
        return successful_generations

def main():
    print("="*80)
    print("CISCO CONFIGURATION DATASET GENERATOR")
    print("Using codegemma:7b - Saving to generated_data.csv")
    print("="*80)
    
    # Check if Ollama is running
    try:
        ollama.list()
        print("✓ Ollama service is running")
    except:
        print("✗ Ollama service not running. Please start it with: ollama serve")
        return
    
    # Initialize generator
    print("\nInitializing generator...")
    generator = CiscoConfigDatasetGenerator(
        progress_file="generation_progress.json"
    )
    
    # Ask for batch size
    print("\nEnter batch size (press Enter for 250):")
    user_input = input("Batch size: ").strip()
    
    try:
        batch_size = int(user_input) if user_input else 250
    except ValueError:
        print("Invalid input. Using default: 250")
        batch_size = 250
    
    # Ask about resuming
    if os.path.exists("generation_progress.json") and os.path.exists("generated_data.csv"):
        print(f"\nFound existing dataset: generated_data.csv")
        print(f"Previous progress found. Resume from where we left off? (y/n):")
        resume = input("Resume? ").strip().lower() == 'y'
    else:
        resume = False
    
    # Generate batch
    print(f"\nStarting generation of {batch_size} requirements...")
    print(f"Dataset will be saved to: generated_data.csv")
    print("Each requirement will be saved immediately upon generation.")
    print("You can stop at any time with Ctrl+C and resume later.\n")
    
    try:
        generated = generator.generate_batch(batch_size=batch_size, resume=resume)
        
        # Final summary
        print(f"\n{'='*80}")
        print("FINAL SUMMARY")
        print(f"{'='*80}")
        print(f"Dataset file: generated_data.csv")
        print(f"Total requirements: {generated}")
        print(f"Progress file: generation_progress.json")
        
        # Show dataset stats
        if os.path.exists("generated_data.csv"):
            df = pd.read_csv("generated_data.csv")
            print(f"\nDataset statistics:")
            print(f"  Total rows: {len(df)}")
            print(f"  Columns: {list(df.columns)}")
            
            # Show goals distribution
            if 'goal' in df.columns:
                print(f"\nGoals distribution:")
                goal_counts = df['goal'].value_counts()
                for goal, count in goal_counts.items():
                    print(f"  {goal}: {count}")
        
    except KeyboardInterrupt:
        print(f"\n\n⚠️  Generation interrupted by user.")
        print(f"Dataset saved to: generated_data.csv")
        print(f"Generated so far: {generator.progress['generated_count']} requirements")
        print(f"You can resume later with the same command.")
    except Exception as e:
        print(f"\n❌ Error during generation: {e}")
        print(f"Dataset saved to: generated_data.csv")
        print(f"Progress saved. You can resume later.")

if __name__ == "__main__":
    main()