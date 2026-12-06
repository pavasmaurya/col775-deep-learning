import json
import os
import glob

def extract_all_final_metrics():
    histories_dir = "histories"
    output_file = "final_mt_metrics.json"
    
    # Dictionary to hold all final results
    all_final_metrics = {}

    # Find all json files in the histories folder
    json_files = glob.glob(os.path.join(histories_dir, "*.json"))
    
    if not json_files:
        print(f"No JSON files found in {histories_dir}/")
        return

    for file_path in json_files:
        # Extract the model name from the filename (e.g., "Model1_NoAttention")
        model_name = os.path.basename(file_path).replace('.json', '')
        
        with open(file_path, 'r') as f:
            history = json.load(f)
            
        model_metrics = {}
        # Iterate through the lists (train_loss, val_bleu, etc.)
        for metric, values in history.items():
            if isinstance(values, list) and len(values) > 0:
                # Grab the final epoch's value and round it to 2 decimal places
                model_metrics[metric] = round(values[-1], 2)
                
        all_final_metrics[model_name] = model_metrics

    # Save the aggregated results to a single JSON file
    with open(output_file, 'w') as f:
        json.dump(all_final_metrics, f, indent=4)

    print(f"Successfully processed {len(json_files)} history files.")
    print(f"Final metrics saved to: {output_file}")
    print("Please upload this file so we can generate the LaTeX table!")

if __name__ == "__main__":
    extract_all_final_metrics()