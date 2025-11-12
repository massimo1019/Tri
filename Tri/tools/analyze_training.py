import os
import torch
import matplotlib.pyplot as plt
import re
import numpy as np

# Set matplotlib font settings
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # Use standard sans-serif font
plt.rcParams['axes.unicode_minus'] = False  # Properly display minus signs

def extract_epoch_number(filename):
    """
    Extract epoch number from filename, support multiple formats
    """
    patterns = [
        r'epoch_?(\d+)',  # epoch_001 or epoch001
        r'(\d+)\.pth',    # 001.pth
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, filename)
        if matches:
            return int(matches[0])
    
    return -1

def load_and_analyze_checkpoints(model_save_path):
    """
    Load all checkpoint files and analyze training metrics
    """
    checkpoints = []
    
    # Get all pth files
    pth_files = [f for f in os.listdir(model_save_path) if f.endswith('.pth')]
    
    # Sort by epoch, files without epoch number go to the end
    pth_files.sort(key=lambda x: extract_epoch_number(x))
    
    print(f"Found {len(pth_files)} checkpoint files")
    
    for pth_file in pth_files:
        # Skip loss_history.pth as it's not a checkpoint file
        if pth_file == 'loss_history.pth':
            print(f"Skipping file: {pth_file} (loss history file)")
            continue
            
        try:
            file_path = os.path.join(model_save_path, pth_file)
            checkpoint = torch.load(file_path, map_location='cpu')
            
            # Extract epoch information
            epoch = checkpoint.get('epoch', 0)
            # If no epoch in checkpoint, try to extract from filename
            if epoch == 0:
                epoch = extract_epoch_number(pth_file)
                if epoch == -1:
                    epoch = 0
            
            loss = checkpoint.get('loss', None)
            
            checkpoint_info = {
                'filename': pth_file,
                'epoch': epoch,
                'loss': loss,
                'file_path': file_path
            }
            
            # Try to get more training metrics
            if 'optimizer_state' in checkpoint:
                optimizer_state = checkpoint['optimizer_state']
                if 'param_groups' in optimizer_state and len(optimizer_state['param_groups']) > 0:
                    checkpoint_info['learning_rate'] = optimizer_state['param_groups'][0]['lr']
            elif 'optimizer' in checkpoint:
                optimizer_state = checkpoint['optimizer']
                if 'param_groups' in optimizer_state and len(optimizer_state['param_groups']) > 0:
                    checkpoint_info['learning_rate'] = optimizer_state['param_groups'][0]['lr']
            
            checkpoints.append(checkpoint_info)
            print(f"Loaded: {pth_file}, epoch: {epoch}")
            
        except Exception as e:
            print(f"Error loading file {pth_file}: {e}")
    
    # Filter out files with epoch = -1 and re-sort by epoch
    valid_checkpoints = [cp for cp in checkpoints if cp['epoch'] >= 0]
    valid_checkpoints.sort(key=lambda x: x['epoch'])
    
    return valid_checkpoints

def plot_training_metrics(checkpoints):
    """
    Plot training metrics changes
    """
    if not checkpoints:
        print("No valid checkpoint data found")
        return
    
    # Extract data
    epochs = [cp['epoch'] for cp in checkpoints]
    
    # Extract various loss components
    loss_total = []
    loss_bev = []
    loss_2d = []
    loss_offset = []
    loss_z = []
    
    for cp in checkpoints:
        if cp['loss'] is not None and isinstance(cp['loss'], dict):
            loss_dict = cp['loss']
            loss_total.append(loss_dict.get('loss_total', float('nan')))
            loss_bev.append(loss_dict.get('loss_bev', float('nan')))
            loss_2d.append(loss_dict.get('loss_2d', float('nan')))
            loss_offset.append(loss_dict.get('loss_offset', float('nan')))
            loss_z.append(loss_dict.get('loss_z', float('nan')))
        else:
            loss_total.append(float('nan'))
            loss_bev.append(float('nan'))
            loss_2d.append(float('nan'))
            loss_offset.append(float('nan'))
            loss_z.append(float('nan'))
    
    # Get learning rates (if available)
    learning_rates = []
    for cp in checkpoints:
        if 'learning_rate' in cp:
            learning_rates.append(cp['learning_rate'])
        else:
            learning_rates.append(float('nan'))
    
    # Create plots - total loss and component losses
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot total loss curve
    ax1.plot(epochs, loss_total, 'b-o', linewidth=2, markersize=4, label='Total Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Total Loss Curve')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot component loss curves
    ax2.plot(epochs, loss_bev, 'r-o', linewidth=2, markersize=4, label='BEV Loss')
    ax2.plot(epochs, loss_2d, 'g-o', linewidth=2, markersize=4, label='2D Loss')
    ax2.plot(epochs, loss_offset, 'c-o', linewidth=2, markersize=4, label='Offset Loss')
    ax2.plot(epochs, loss_z, 'm-o', linewidth=2, markersize=4, label='Z-axis Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Component Loss Curves')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot learning rate curve (if valid data exists)
    valid_lr_indices = [i for i, lr in enumerate(learning_rates) if not np.isnan(lr)]
    if valid_lr_indices:
        valid_lr_epochs = [epochs[i] for i in valid_lr_indices]
        valid_lrs = [learning_rates[i] for i in valid_lr_indices]
        
        # Fixed color format issue
        ax3.plot(valid_lr_epochs, valid_lrs, color='orange', marker='s', linewidth=2, markersize=4, label='Learning Rate')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_title('Learning Rate Curve')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
    else:
        ax3.text(0.5, 0.5, 'No Learning Rate Data', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Learning Rate Curve')
    
    # Plot loss component distribution (last epoch)
    if not any(np.isnan([loss_bev[-1], loss_2d[-1], loss_offset[-1], loss_z[-1]])):
        ax4.pie([loss_bev[-1], loss_2d[-1], loss_offset[-1], loss_z[-1]], 
                labels=['BEV Loss', '2D Loss', 'Offset Loss', 'Z-axis Loss'],
                autopct='%1.1f%%', colors=['red', 'green', 'cyan', 'magenta'])
        ax4.set_title(f'Epoch {epochs[-1]} Loss Component Distribution')
    else:
        ax4.text(0.5, 0.5, 'No Loss Data', ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Loss Component Distribution')
    
    plt.tight_layout()
    plt.savefig('../saved_model/training_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create detailed loss component plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    loss_components = [
        (loss_bev, 'BEV Loss', 'red'),
        (loss_2d, '2D Loss', 'green'),
        (loss_offset, 'Offset Loss', 'cyan'),
        (loss_z, 'Z-axis Loss', 'magenta')
    ]
    
    for i, (loss_data, title, color) in enumerate(loss_components):
        axes[i].plot(epochs, loss_data, color=color, marker='o', linewidth=2, markersize=4, label=title)
        axes[i].set_xlabel('Epoch')
        axes[i].set_ylabel('Loss')
        axes[i].set_title(title + ' Curve')
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()
    
    plt.tight_layout()
    plt.savefig('../saved_model/loss_components.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    print("\n=== Training Statistics ===")
    print(f"Training epochs: {len(epochs)}")
    print(f"Start epoch: {epochs[0]}, End epoch: {epochs[-1]}")
    
    if loss_total and not all(np.isnan(loss_total)):
        min_loss = np.nanmin(loss_total)
        max_loss = np.nanmax(loss_total)
        min_epoch = epochs[np.nanargmin(loss_total)]
        max_epoch = epochs[np.nanargmax(loss_total)]
        
        print(f"\nTotal Loss:")
        print(f"  Minimum loss: {min_loss:.6f} (epoch {min_epoch})")
        print(f"  Maximum loss: {max_loss:.6f} (epoch {max_epoch})")
        print(f"  Final loss: {loss_total[-1]:.6f}")
        print(f"  Reduction: {loss_total[0] - loss_total[-1]:.6f}")
        print(f"  Reduction percentage: {(loss_total[0] - loss_total[-1]) / loss_total[0] * 100:.2f}%")
    
    # Statistics for each loss component
    loss_names = ['BEV Loss', '2D Loss', 'Offset Loss', 'Z-axis Loss']
    loss_data_list = [loss_bev, loss_2d, loss_offset, loss_z]
    
    for name, data in zip(loss_names, loss_data_list):
        if data and not all(np.isnan(data)):
            initial = data[0]
            final = data[-1]
            if not np.isnan(initial) and not np.isnan(final):
                reduction = initial - final
                reduction_pct = (reduction / initial * 100) if initial != 0 else 0
                print(f"\n{name}:")
                print(f"  Initial value: {initial:.6f}")
                print(f"  Final value: {final:.6f}")
                print(f"  Reduction: {reduction:.6f}")
                print(f"  Reduction percentage: {reduction_pct:.2f}%")
    
    valid_lrs = [lr for lr in learning_rates if not np.isnan(lr)]
    if valid_lrs:
        print(f"\nLearning Rate:")
        print(f"  Initial learning rate: {valid_lrs[0]:.2e}")
        print(f"  Final learning rate: {valid_lrs[-1]:.2e}")

def analyze_loss_history(model_save_path):
    """
    Analyze loss_history.pth file
    """
    loss_history_path = os.path.join(model_save_path, 'loss_history.pth')
    if os.path.exists(loss_history_path):
        try:
            loss_history = torch.load(loss_history_path, map_location='cpu')
            print(f"\n=== Loss History Analysis ===")
            print(f"Loss history type: {type(loss_history)}")
            if isinstance(loss_history, list):
                print(f"Loss history length: {len(loss_history)}")
                if len(loss_history) > 0:
                    print(f"First element type: {type(loss_history[0])}")
                    if isinstance(loss_history[0], dict):
                        print("Available keys:", list(loss_history[0].keys()))
        except Exception as e:
            print(f"Error loading loss_history.pth: {e}")

# Main program
if __name__ == "__main__":
    model_save_path = "../saved_model/openlane"
    
    # Check if path exists
    if not os.path.exists(model_save_path):
        print(f"Path {model_save_path} does not exist")
        exit(1)
    
    # List all files first
    print("Files in directory:")
    for f in os.listdir(model_save_path):
        if f.endswith('.pth'):
            print(f"  {f}")
    
    # Load checkpoints
    checkpoints = load_and_analyze_checkpoints(model_save_path)
    
    if checkpoints:
        # Plot metrics
        plot_training_metrics(checkpoints)
        
        # Analyze loss history
        analyze_loss_history(model_save_path)
        
        # Save data to file
        import json
        summary_data = []
        for cp in checkpoints:
            loss_info = {}
            if cp['loss'] and isinstance(cp['loss'], dict):
                for key, value in cp['loss'].items():
                    if torch.is_tensor(value):
                        loss_info[key] = float(value)
                    else:
                        loss_info[key] = value
            
            summary_data.append({
                'filename': cp['filename'],
                'epoch': cp['epoch'],
                'loss': loss_info,
                'learning_rate': cp.get('learning_rate', 'N/A')
            })
        
        # Ensure directory exists
        os.makedirs('../saved_model', exist_ok=True)
        with open('../saved_model/training_summary.json', 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)
        
        print(f"\nDetailed data saved to: ../saved_model/training_summary.json")
        print(f"Charts saved to: ../saved_model/training_metrics.png")
        print(f"Loss component charts saved to: ../saved_model/loss_components.png")
    else:
        print("No valid checkpoint files found")
