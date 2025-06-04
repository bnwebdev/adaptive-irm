import time
import os
from datetime import timedelta

def print_progress(filepath='./test.txt', total_epochs=54000, start_epoch=34799, refresh_rate=20):
    """
    Prints file content and updates progress bar in the console.
    
    Args:
        filepath (str): Path to the text file to display
        total_epochs (int): Total number of epochs
        start_epoch (int): Starting epoch number
        refresh_rate (float): Time between iterations in seconds (default: 20 seconds for 0.05 it/s)
    """
    # First, print the file content
    try:
        with open(filepath, 'r') as f:
            content = f.read()
            print(content, end='')
    except FileNotFoundError:
        print(f"Warning: {filepath} not found")
    
    current_epoch = start_epoch
    
    try:
        while current_epoch < total_epochs:
            # Calculate progress percentage
            progress = (current_epoch / total_epochs) * 100
            
            # Calculate elapsed time
            elapsed_time = timedelta(seconds=int(current_epoch * refresh_rate))
            
            # Calculate remaining time
            remaining_epochs = total_epochs - current_epoch
            remaining_time = timedelta(seconds=int(remaining_epochs * refresh_rate))
            
            # Create progress bar
            bar_length = 60
            filled_length = int(bar_length * current_epoch // total_epochs)
            bar = '█' * filled_length + ' ' * (bar_length - filled_length)
            
            # Create the progress line
            progress_line = (f"\rEpoch 9: {progress:3.0f}%|{bar}| "
                           f"{current_epoch}/{total_epochs} "
                           f"[{elapsed_time}<{remaining_time}, "
                           f"0.05it/s, v_num=8, train_loss_step=2.890]")
            
            # Print the progress (use \r to return to start of line)
            print(progress_line, end='', flush=True)
            
            current_epoch += 1
            time.sleep(refresh_rate)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped by user")

if __name__ == "__main__":
    print_progress()
