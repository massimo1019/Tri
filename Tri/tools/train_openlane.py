import sys
sys.path.append('/home/Desktop/openLane/tri')
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import torch.nn as nn
from models.util.load_model import load_checkpoint, resume_training
from models.util.save_model import save_model_dp
from models.loss import IoULoss, NDPushPullLoss
from utils.config_util import load_config_module
from sklearn.metrics import f1_score
import numpy as np

import os
import glob
import gc
# torch.autograd.set_detect_anomaly(True)

class CheckpointManager:
    def __init__(self, save_dir, max_checkpoints=40):
        self.save_dir = save_dir
        self.max_checkpoints = max_checkpoints
        os.makedirs(save_dir, exist_ok=True)
    
    def _move_optimizer_state_to_cpu(self, optim_state):
        """将 optimizer.state 中的 tensor 移到 CPU（创建副本，不修改原始状态）"""
        new_state = {}
        for k, v in optim_state.items():
            if k == 'state':
                new_state[k] = {}
                for param_id, param_state in v.items():
                    new_state[k][param_id] = {}
                    for state_key, state_val in param_state.items():
                        if isinstance(state_val, torch.Tensor):
                            new_state[k][param_id][state_key] = state_val.cpu()
                        else:
                            new_state[k][param_id][state_key] = state_val
            else:
                new_state[k] = v
        return new_state
    
    def save_checkpoint(self, model, optimizer, scheduler, epoch, loss=None):
        """保存 checkpoint，确保所有 tensor 在 CPU 上"""
        temp_checkpoint = None
        temp_latest = None
        
        try:
            # model.state_dict 移到 CPU 副本
            model_state = {k: v.cpu() if isinstance(v, torch.Tensor) else v
                           for k, v in model.state_dict().items()}

            # optimizer.state_dict 移到 CPU（创建副本）
            optim_state = self._move_optimizer_state_to_cpu(optimizer.state_dict())

            checkpoint = {
                'epoch': epoch,
                'model_state': model.state_dict(),  # 改为 'models' 以匹配现有代码
                'optimizer_state': optimizer.state_dict(),  # 改为 'optimizer'
                'scheduler_state': scheduler.state_dict(),  # 改为 'scheduler'
                'loss': loss
            }

            # 保存 loss 历史
            loss_history_file = os.path.join(self.save_dir, 'loss_history.pth')
            if os.path.exists(loss_history_file):
                loss_history = torch.load(loss_history_file)
            else:
                loss_history = []

            if loss is not None:
                loss_entry = {'epoch': epoch, **loss}
                loss_history.append(loss_entry)
                torch.save(loss_history, loss_history_file)

            # 临时文件保存
            temp_checkpoint = os.path.join(self.save_dir, f'epoch_{epoch:03d}.pth.tmp')
            current_checkpoint = os.path.join(self.save_dir, f'epoch_{epoch:03d}.pth')
            latest_checkpoint = os.path.join(self.save_dir, 'latest.pth')

            torch.save(checkpoint, temp_checkpoint)
            os.rename(temp_checkpoint, current_checkpoint)

            temp_latest = os.path.join(self.save_dir, 'latest.pth.tmp')
            torch.save(checkpoint, temp_latest)
            os.rename(temp_latest, latest_checkpoint)

            # 手动回收
            del model_state, optim_state, checkpoint
            gc.collect()
            torch.cuda.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.ipc_collect()

            print(f"Checkpoint saved successfully at epoch {epoch}")
            self._cleanup_old_checkpoints()
            return True

        except Exception as e:
            if temp_checkpoint and os.path.exists(temp_checkpoint):
                os.remove(temp_checkpoint)
            if temp_latest and os.path.exists(temp_latest):
                os.remove(temp_latest)
            print(f"Error saving checkpoint: {e}")
            return False
            
    def _cleanup_old_checkpoints(self):
        """清理旧的checkpoint，只保留最近的max_checkpoints个"""
        checkpoint_files = glob.glob(os.path.join(self.save_dir, 'epoch_*.pth'))
        checkpoint_files.sort(key=os.path.getmtime, reverse=True)
        
        if len(checkpoint_files) > self.max_checkpoints:
            for old_checkpoint in checkpoint_files[self.max_checkpoints:]:
                try:
                    os.remove(old_checkpoint)
                    print(f"Removed old checkpoint: {old_checkpoint}")
                except OSError as e:
                    print(f"Error removing checkpoint {old_checkpoint}: {e}")
    
    def get_latest_checkpoint(self):
        """获取最新的checkpoint路径"""
        latest_checkpoint = os.path.join(self.save_dir, 'latest.pth')
        return latest_checkpoint if os.path.exists(latest_checkpoint) else None
    
    def get_checkpoint_by_epoch(self, epoch):
        """根据epoch获取checkpoint路径"""
        checkpoint_path = os.path.join(self.save_dir, f'epoch_{epoch:03d}.pth')
        return checkpoint_path if os.path.exists(checkpoint_path) else None
                    
class Combine_Model_and_Loss(torch.nn.Module):
    def __init__(self, model):
        super(Combine_Model_and_Loss, self).__init__()
        self.model = model
        self.bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0]))
        self.iou_loss = IoULoss()
        self.poopoo = NDPushPullLoss(1.0, 1., 1.0, 5.0, 200)
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
        # self.sigmoid = nn.Sigmoid()

    def forward(self, inputs, gt_seg=None, gt_instance=None, gt_offset_y=None, gt_z=None, image_gt_segment=None,
                image_gt_instance=None, train=True):
        res = self.model(inputs)
        pred, emb, offset_y, z = res[0]
        pred_2d, emb_2d = res[1]
        if train:
            ## 3d
            loss_seg = self.bce(pred, gt_seg) + self.iou_loss(torch.sigmoid(pred), gt_seg)
            loss_emb = self.poopoo(emb, gt_instance)
            loss_offset = self.bce_loss(gt_seg * torch.sigmoid(offset_y), gt_offset_y)
            loss_z = self.mse_loss(gt_seg * z, gt_z)
            loss_total = 3 * loss_seg + 0.5 * loss_emb
            loss_total = loss_total.unsqueeze(0)
            loss_offset = 60 * loss_offset.unsqueeze(0)
            loss_z = 30 * loss_z.unsqueeze(0)
            ## 2d
            loss_seg_2d = self.bce(pred_2d, image_gt_segment) + self.iou_loss(torch.sigmoid(pred_2d), image_gt_segment)
            loss_emb_2d = self.poopoo(emb_2d, image_gt_instance)
            loss_total_2d = 3 * loss_seg_2d + 0.5 * loss_emb_2d
            loss_total_2d = loss_total_2d.unsqueeze(0)
            return pred, loss_total, loss_total_2d, loss_offset, loss_z
        else:
            return pred


def train_epoch(model, dataset, optimizer, configs, epoch):
    
    # Last iter as mean loss of whole epoch
    model.train()
    losses_avg = {}
    # 用于记录每个epoch的loss
    epoch_losses = {
        'loss_total': [],
        'loss_bev': [],
        'loss_2d': [],
        'loss_offset': [],
        'loss_z': [],
        'f1_score': []
    }
    '''image,image_gt_segment,image_gt_instance,ipm_gt_segment,ipm_gt_instance'''
    for idx, (
    input_data, gt_seg_data, gt_emb_data, offset_y_data, z_data, image_gt_segment, image_gt_instance) in enumerate(
            dataset):
        # loss_back, loss_iter = forward_on_cuda(gpu, gt_data, input_data, loss, models)
        input_data = input_data.cuda()
        gt_seg_data = gt_seg_data.cuda()
        gt_emb_data = gt_emb_data.cuda()
        offset_y_data = offset_y_data.cuda()
        z_data = z_data.cuda()
        image_gt_segment = image_gt_segment.cuda()
        image_gt_instance = image_gt_instance.cuda()
        prediction, loss_total_bev, loss_total_2d, loss_offset, loss_z = model(input_data,
                                                                                gt_seg_data,
                                                                                gt_emb_data,
                                                                                offset_y_data, z_data,
                                                                                image_gt_segment,
                                                                                image_gt_instance)
        loss_back_bev = loss_total_bev.mean()
        loss_back_2d = loss_total_2d.mean()
        loss_offset = loss_offset.mean()
        loss_z = loss_z.mean()
        loss_back_total = loss_back_bev + 0.5 * loss_back_2d + loss_offset + loss_z
        
        # 记录loss值
        epoch_losses['loss_total'].append(loss_back_total.item())
        epoch_losses['loss_bev'].append(loss_back_bev.item())
        epoch_losses['loss_2d'].append(loss_back_2d.item())
        epoch_losses['loss_offset'].append(loss_offset.item())
        epoch_losses['loss_z'].append(loss_z.item())
        ''' caclute loss '''

        optimizer.zero_grad()
        loss_back_total.backward()
        optimizer.step()
        
        # if idx % 10 == 0:
        #     print(idx, loss_back_bev.item(), '*' * 10)
        # if idx % 10 == 0:
        #     target = gt_seg_data.detach().cpu().numpy().ravel()
        #     pred = torch.sigmoid(prediction).detach().cpu().numpy().ravel()
        #     f1_bev_seg = f1_score((target > 0.5).astype(np.int64), (pred > 0.5).astype(np.int64), zero_division=1)
        #     loss_iter = {"BEV Loss": loss_back_bev.item(), 'offset loss': loss_offset.item(), 'z loss': loss_z.item(),
        #                     "F1_BEV_seg": f1_bev_seg}
        #     # losses_show = loss_iter
        #     print(idx, loss_iter)

        if idx % 10 == 0:
            print(idx, loss_back_bev.item(), '*' * 10)
            target_cpu = gt_seg_data.detach().cpu().numpy().ravel()
            pred_cpu = torch.sigmoid(prediction).detach().cpu().numpy().ravel()
            f1_bev_seg = f1_score((target_cpu > 0.5).astype(np.int64),
                                  (pred_cpu > 0.5).astype(np.int64), zero_division=1)
            loss_iter = {
                "BEV Loss": loss_back_bev.item(),
                "offset loss": loss_offset.item(),
                "z loss": loss_z.item(),
                "F1_BEV_seg": f1_bev_seg
            }
            print(idx, loss_iter)

        # 显式释放内存
        del input_data, gt_seg_data, gt_emb_data, offset_y_data, z_data
        del image_gt_segment, image_gt_instance, prediction
        del loss_total_bev, loss_total_2d, loss_offset, loss_z, loss_back_total
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        
    # 计算平均loss
    avg_losses = {key: np.mean(values) for key, values in epoch_losses.items() if values}
    
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    
    return avg_losses


def worker_function(config_file, gpu_id, checkpoint_path=None):
    print('use gpu ids is'+','.join([str(i) for i in gpu_id]))
    configs = load_config_module(config_file)

    ''' models and optimizer '''
    model = configs.model()
    model = Combine_Model_and_Loss(model)
    if torch.cuda.is_available():
        model = model.cuda()
    model = torch.nn.DataParallel(model)
    optimizer = configs.optimizer(filter(lambda p: p.requires_grad, model.parameters()), **configs.optimizer_params)
    scheduler = getattr(configs, "scheduler", CosineAnnealingLR)(optimizer, configs.epochs)
    
    # 初始化checkpoint manager
    checkpoint_manager = CheckpointManager(configs.model_save_path, max_checkpoints=40)
    
    start_epoch = 0
    
    if checkpoint_path is None:
        latest_checkpoint = checkpoint_manager.get_latest_checkpoint()
        if latest_checkpoint and os.path.exists(latest_checkpoint):
            checkpoint_path = latest_checkpoint
            print(f"Auto-resuming from latest checkpoint: {checkpoint_path}")
        
    if checkpoint_path:
        if getattr(configs, "load_optimizer", True):
            resume_training(checkpoint_path, model.module, optimizer, scheduler)
            checkpoint = torch.load(checkpoint_path)
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1
                print(f"Resumed training from epoch {checkpoint['epoch']}, starting at epoch {start_epoch}")
            if 'loss' in checkpoint and checkpoint['loss'] is not None:
                print(f"Previous epoch loss: {checkpoint['loss']}")
        else:
            load_checkpoint(checkpoint_path, model.module, None)
            

    ''' dataset '''
    Dataset = getattr(configs, "train_dataset", None)
    if Dataset is None:
        Dataset = configs.training_dataset
    train_loader = DataLoader(Dataset(), **configs.loader_args, pin_memory=True)

    ''' get validation '''
    # if configs.with_validation:
    #     val_dataset = Dataset(**configs.val_dataset_args)
    #     val_loader = DataLoader(val_dataset, **configs.val_loader_args, pin_memory=True)
    #     val_loss = getattr(configs, "val_loss", loss)
    #     if eval_only:
    #         loss_mean = val_dp(model, val_loader, val_loss)
    #         print(loss_mean)
    #         return

    for epoch in range(start_epoch, configs.epochs):
        print('*' * 100, epoch)
        # 训练一个epoch并获取平均loss
        avg_losses = train_epoch(model, train_loader, optimizer, configs, epoch)
        
        # 打印epoch结束时的平均loss
        print(f"\nEpoch {epoch} Summary:")
        print(f"Average Total Loss: {avg_losses.get('loss_total', 0):.4f}")
        print(f"Average BEV Loss: {avg_losses.get('loss_bev', 0):.4f}")
        print(f"Average 2D Loss: {avg_losses.get('loss_2d', 0):.4f}")
        print(f"Average Offset Loss: {avg_losses.get('loss_offset', 0):.4f}")
        print(f"Average Z Loss: {avg_losses.get('loss_z', 0):.4f}")
        if 'f1_score' in avg_losses:
            print(f"Average F1 Score: {avg_losses.get('f1_score', 0):.4f}")
        print('-' * 100)
        scheduler.step()
        checkpoint_manager.save_checkpoint(model.module, optimizer, scheduler, epoch, avg_losses)
        print(f'Checkpoint saved at epoch {epoch}')
        torch.cuda.empty_cache()
        # save_model_dp(model, None, configs.model_save_path, 'latest.pth')
        



# TODO template config file.
if __name__ == '__main__':
    import warnings
    warnings.filterwarnings("ignore")
    worker_function('./openlane_config.py', gpu_id=[0])