import subprocess
import time
import psutil
import os
import sys
import logging
from datetime import datetime

def run_script(script_name):
    print(f"\n{'='*60}")
    print(f"RUNNING: {script_name}")
    print(f"{'='*60}")
    
    logging.info(f"Starting script: {script_name}")
    start_time = time.time()
    last_output_time = start_time
    
    # We want to use the virtual environment python if it exists
    venv_python = "venv/bin/python" if os.path.exists("venv/bin/python") else sys.executable
    
    # Set environment to disable buffering and enable simple progress
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'
    
    # Use unbuffered output to see real-time progress
    logging.info(f"Executing: {venv_python} -u {script_name}")
    process = subprocess.Popen(
        [venv_python, "-u", script_name],  # -u flag disables buffering
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,  # Line buffered
        env=env
    )
    
    max_memory = 0
    p = psutil.Process(process.pid)
    output_line_count = 0
    
    # Timeout for detecting stuck scripts (5 minutes without output)
    STUCK_TIMEOUT = 300
    
    while True:
        try:
            # Poll memory usage
            if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                mem = p.memory_info().rss / (1024 * 1024) # MB
                if mem > max_memory:
                    max_memory = mem
                    
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                print(output.strip())
                output_line_count += 1
                last_output_time = time.time()
                
                # Log progress every 50 lines
                if output_line_count % 50 == 0:
                    logging.info(f"{script_name}: Running... ({output_line_count} lines output, {int(time.time() - start_time)}s elapsed)")
            
            # Check if script appears stuck
            current_time = time.time()
            if current_time - last_output_time > STUCK_TIMEOUT:
                logging.warning(f"{script_name}: No output for {STUCK_TIMEOUT}s - script may be stuck!")
                logging.warning(f"Process status: {p.status() if p.is_running() else 'Not running'}")
                last_output_time = current_time  # Reset to avoid spam
                
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
            
    rc = process.poll()
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"\n[Completed {script_name}] Duration: {duration:.1f}s | Max Memory: {max_memory:.1f} MB")
    
    if rc != 0:
        logging.error(f"FAILURE: {script_name} failed with return code {rc}")
        logging.error(f"Duration before failure: {duration:.1f}s")
        logging.error(f"Max memory used: {max_memory:.1f} MB")
        print(f"Error: {script_name} failed with return code {rc}")
        print("Stopping pipeline.")
        exit(rc)
    else:
        logging.info(f"SUCCESS: {script_name} completed successfully")
        logging.info(f"Duration: {duration:.1f}s | Max Memory: {max_memory:.1f} MB | Output lines: {output_line_count}")
        
    return duration, max_memory

def check_memory(min_gb=8.0):
    """Checks if the system has enough RAM to proceed."""
    mem = psutil.virtual_memory()
    total_gb = mem.total / (1024**3)
    available_gb = mem.available / (1024**3)
    
    logging.info(f"System Memory Check: Total={total_gb:.1f}GB, Available={available_gb:.1f}GB")
    
    if available_gb < min_gb:
        logging.error(f"INSUFFICIENT RAM: System has {available_gb:.1f}GB available, but {min_gb}GB is required.")
        print(f"\n{'!'*60}")
        print(f"ERROR: Insufficient available system memory (RAM).")
        print(f"Required: {min_gb} GB")
        print(f"Detected Available: {available_gb:.1f} GB (Total: {total_gb:.1f} GB)")
        print(f"{'!'*60}\n")
        print("Please free up memory by closing other applications or run on a system with more RAM.")
        sys.exit(1)
    
    logging.info("Memory check passed (Available RAM >= Required).")

def main():
    # Configure logging
    log_filename = f"distillation_demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    
    # Perform initial RAM check
    check_memory(min_gb=8.0)
    
    logging.info("="*60)
    logging.info("Starting Knowledge Distillation Demo Pipeline")
    logging.info("="*60)
    
    print("Starting Knowledge Distillation Demo Pipeline")
    print("WARNING: This demo requires the Hugging Face `google/gemma-3-270m-it` model.")
    print("Make sure you have logged in via `huggingface-cli login` and accepted the Gemma terms.")
    print("For full execution, 8GB of RAM + MPS capability on Mac is required.\n")
    print(f"Logging to: {log_filename}\n")
    
    total_start = time.time()
    
    stats = {}
    
    scripts = [
        "generate_dataset.py",
        "evaluate_before.py",
        "train_student.py",
        "evaluate_after.py",
        "metrics.py"
    ]
    
    for idx, script in enumerate(scripts, 1):
        logging.info(f"Pipeline progress: {idx}/{len(scripts)} scripts")
        try:
            dur, mem = run_script(script)
            stats[script] = {"duration": dur, "memory": mem}
        except Exception as e:
            logging.error(f"Unexpected error running {script}: {e}")
            raise
        
    total_duration = time.time() - total_start
    logging.info(f"All scripts completed successfully in {total_duration:.1f}s")
    
    print(f"\n{'='*60}")
    print(f"{'PIPELINE SUMMARY':^60}")
    print(f"{'='*60}")
    print(f"{'Phase':<22} | {'Duration (s)':<15} | {'Max Memory (MB)':<15}")
    print("-" * 60)
    
    for script, data in stats.items():
        print(f"{script:<22} | {data['duration']:<15.1f} | {data['memory']:<15.1f}")
        
    print("-" * 60)
    print(f"{'TOTAL':<22} | {total_duration:<15.1f} | {'-':<15}")
    print(f"{'='*60}\nKnowledge Distillation Demo complete!")
    
    logging.info("="*60)
    logging.info("PIPELINE COMPLETE - All stages successful!")
    logging.info(f"Total execution time: {total_duration:.1f}s")
    logging.info("="*60)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.warning("Pipeline interrupted by user (Ctrl+C)")
        print("\nPipeline interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logging.error(f"Pipeline failed with unexpected error: {e}", exc_info=True)
        print(f"\nPipeline failed: {e}")
        sys.exit(1)
