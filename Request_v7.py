import requests
import os
import pandas as pd
import ollama
import time
import sys

# Replace with the appropriate values
SERVER_IP = "192.168.1.34"
SERVER_PORT = 5000

def request_status():
    try:
        response = requests.get(f"http://{SERVER_IP}:{SERVER_PORT}/topology")
        if response.status_code == 200:
            return response.json()
        else:
            return f"Failed to retrieve topology information. Status code: {response.status_code}"
    except Exception as e:
        return f"An error occurred: {str(e)}"

def combine_datasets(directory):
    combined_data = pd.DataFrame()
    for filename in os.listdir(directory):
        if filename.endswith(".csv"):
            file_path = os.path.join(directory, filename)
            data = pd.read_csv(file_path, sep='\t')
            combined_data = pd.concat([combined_data, data], ignore_index=True)
    return combined_data

def append_to_csv(filename, row_data):
    """ Append a row of results to the CSV file iteratively. """
    file_exists = os.path.isfile(filename)
    df = pd.DataFrame([row_data])
    df.to_csv(filename, sep='\t', mode='a', header=not file_exists, index=False)

def info(cat, information):
    print(f"\n------------------------ {cat} ----------------------------\n")
    print(information)

classifier = """
|system| >You are a network administrator, and your task is to classify the user {requirement} just as {type} to identify the configuration context. The {type} is the acronym from each category: CP, RP, ACL, or TN. Avoid adding anything else. [CP: Configuration Properties; RP: Routing Protocol; ACL: Access Control List; TN: Tunnels]. Answer strictly as CP, RP, ACL, or TN with no explanation.</s>
|assistant| >{type}<\s>
|user| >{requirement}
"""

goal = """
|system| >You are a network administrator. Identify from the user {requirement} what is the specific {goal}, and decompose it into specific steps to configure a Cisco router IOS. Ignore basic configurations like routing or interfaces. You are at the global configuration level. List only directly relevant steps with no explanation or assumptions.</s>
|assistant| >
{goal}
~~~
[list of n steps where n is the total number of required steps—do not add this line]
n | step n
"""

config_model = """
|system| >You are a network automation assistant that generates the full configuration based on the user's requirement: {requirement}. Provide a complete, verified Cisco IOS configuration in response with no explanation.
|assistant| >
{configuration}
"""

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python script.py <index>")
        exit()

    index = int(sys.argv[1])
    directory = "requirements"
    config_reqs = combine_datasets(directory)
    results_file = "results.csv"

    if index < 0 or index >= len(config_reqs):
        print(f"Invalid index {index}. Skipping execution.")
        exit()

    requirement = config_reqs.iloc[index]['Requirement']
    info('Requirement from Dataset', requirement)

    # Step 1: Classify requirement type
    start_time_type = time.time()
    req_type = ollama.chat(
        model='zephyr-config-agent-gguf:latest',
        messages=[
            {'role': 'system', 'content': classifier},
            {'role': 'user', 'content': requirement}
        ]
    )
    type_time = time.time() - start_time_type
    req_type_result = req_type['message']['content']
    info('Requirement Type', req_type_result)

    # Step 2: Decompose goal and steps
    start_time_goal = time.time()
    req_goal = ollama.chat(
        model='zephyr-config-agent-gguf:latest',
        messages=[
            {'role': 'system', 'content': goal},
            {'role': 'user', 'content': requirement}
        ]
    )
    goal_time = time.time() - start_time_goal
    req_goal_result = req_goal['message']['content']
    info('Goal and Steps', req_goal_result)

    # Step 3: Generate configuration
    start_time_config = time.time()
    config_response = ollama.chat(
        model='zephyr-config-agent-gguf:latest',
        messages=[
            {'role': 'system', 'content': config_model},
            {'role': 'user', 'content': requirement}
        ]
    )
    config_time = time.time() - start_time_config
    config_result = config_response['message']['content']
    info('Generated Configuration', config_result)

    # Save results iteratively
    row_data = {
        'Requirement': requirement,
        'Requirement Type': req_type_result,
        'Type time': round(type_time, 2),
        'Requirement Steps': req_goal_result,
        'Steps Time': round(goal_time, 2),
        'LLM Translation Agent': "TranslatorAgent",
        'LLM Translation Answer': "Translation Output",
        'Translation Time': round(config_time, 2),
        'LLM Config Agent': "ConfigAgent",
        'LLM Configuration Answer': config_result,
        'Configuration Time': round(config_time, 2)
    }

    append_to_csv(results_file, row_data)

    info('Translation Time', f"{type_time:.2f} seconds")
    info('Configuration Time', f"{config_time:.2f} seconds")

    print(f"\nResults saved iteratively to {results_file}")
