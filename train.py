# torch and visulization
from tqdm             import tqdm
import torch.optim    as optim
from torch.optim      import lr_scheduler
from torchvision      import transforms
from torch.utils.data import DataLoader
from model.parse_args_train import  parse_args

# metric, loss .etc
from model.utils import *
from model.metric import *
from model.loss import *
from model.load_param_data import  load_dataset, load_param

# model
import importlib
from model.Adan import Adan

class Trainer(object):
    def __init__(self, args):
        self.args = args
        torch.cuda.set_device(int(args.gpus))
        self.ROC  = ROCMetric(1, 10)
        self.mIoU = mIoU(1)
        self.PD_FA = PD_FA(args.crop_size)
        self.save_prefix = '_'.join([args.model, args.dataset])
        self.save_dir    = args.save_dir
        nb_filter, num_blocks = load_param(args.channel_size, args.backbone)
        self.bce = nn.BCEWithLogitsLoss()

        # Read image index from TXT
        dataset_dir = args.root + '/' + args.dataset
        train_img_ids, val_img_ids, test_txt = load_dataset(args.root, args.dataset, args.split_method)
        self.val_img_count = len(val_img_ids)  # for FA normalization (per-image, not per-batch)

        # Preprocess and load data
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        trainset        = TrainSetLoader(dataset_dir,img_id=train_img_ids,base_size=args.base_size,crop_size=args.crop_size,transform=train_transform,suffix=args.suffix,resize_mode=args.resize_mode)
        testset         = TestSetLoader (dataset_dir,img_id=val_img_ids,base_size=args.base_size, crop_size=args.crop_size, transform=test_transform,suffix=args.suffix,resize_mode=args.resize_mode)
        self.train_data = DataLoader(dataset=trainset, batch_size=args.train_batch_size, shuffle=True, num_workers=args.workers,drop_last=True, worker_init_fn=worker_init_fn)
        self.test_data  = DataLoader(dataset=testset,  batch_size=args.test_batch_size, num_workers=args.workers,drop_last=False, worker_init_fn=worker_init_fn)
        self.pred_cache = []
        self.pred_cache_length = 10

        # Choose and load model (this paper is finished by one GPU)
        model_module = importlib.import_module(f'model.{args.model}')
        ModelClass = getattr(model_module, args.model)
        model = ModelClass(num_classes=1, input_channels=args.in_channels,
                            num_blocks=num_blocks, nb_filter=nb_filter)

        model           = model.cuda()
        model.apply(weights_init_xavier)
        print("Model Initializing")
        self.model      = model

        # EMA (exponential moving average) of weights — optional, switch via --use_ema
        self.use_ema    = getattr(args, 'use_ema', False)
        self.ema_decay  = getattr(args, 'ema_decay', 0.999)
        self._ema_params = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self.ema_state  = {n: p.data.clone().detach() for n, p in self._ema_params}
        self._ema_backup = {}
        if self.use_ema:
            print(f"EMA enabled, decay={self.ema_decay}")

        # Optimizer and lr scheduling
        if args.optimizer   == 'Adam':
            self.optimizer  = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
        elif args.optimizer == 'Adagrad':
            self.optimizer  = torch.optim.Adagrad(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
        elif args.optimizer == 'Adan':
            self.optimizer = Adan(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
        if args.scheduler   == 'CosineAnnealingLR':
            self.scheduler  = lr_scheduler.CosineAnnealingLR( self.optimizer, T_max=args.epochs, eta_min=args.min_lr)
        self.scheduler.step()

        # Evaluation metrics
        self.best_iou       = 0
        self.best_PD        = 0
        self.best_PD_FA     = 0
        self.best_recall    = [0,0,0,0,0,0,0,0,0,0,0]
        self.best_precision = [0,0,0,0,0,0,0,0,0,0,0]
        self.is_convergent = False

    # Training
    def training(self,epoch):

        tbar = tqdm(self.train_data)
        self.model.train()
        losses = AverageMeter()
        for i, ( data, labels) in enumerate(tbar):
            data   = data.cuda()
            labels = labels.cuda()

            pred = self.model(data)
            loss = SoftIoULoss(pred, labels)
            loss += 10 * self.bce(pred, labels)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if self.use_ema:
                for name, p in self._ema_params:
                    self.ema_state[name].mul_(self.ema_decay).add_(p.data.detach(), alpha=1 - self.ema_decay)
            losses.update(loss.item(), pred.size(0))
            tbar.set_description('Epoch %d, training loss %.4f' % (epoch, losses.avg))
        self.train_loss = losses.avg

    def _ema_swap_in(self):
        """Load EMA weights into the model for evaluation / checkpoint saving."""
        for name, p in self._ema_params:
            self._ema_backup[name] = p.data.clone()
            p.data.copy_(self.ema_state[name])

    def _ema_swap_out(self):
        """Restore live training weights after EMA evaluation."""
        for name, p in self._ema_params:
            p.data.copy_(self._ema_backup[name])
        self._ema_backup = {}

    # Testing
    def testing (self, epoch):
        tbar = tqdm(self.test_data)
        if self.use_ema:
            self._ema_swap_in()
        self.model.eval()
        self.mIoU.reset()
        self.PD_FA.reset()
        losses = AverageMeter()

        with torch.no_grad():
            for i, ( data, labels) in enumerate(tbar):
                data   = data.cuda()
                labels = labels.cuda()
                pred = self.model(data)
                loss = SoftIoULoss(pred, labels)
                loss += 10 * self.bce(pred, labels)

                losses.update(loss.item(), pred.size(0))
                self.ROC .update(pred, labels)
                self.mIoU.update(pred, labels)
                self.PD_FA.update(pred, labels)
                ture_positive_rate, false_positive_rate, recall, precision = self.ROC.get()
                _, mean_IOU = self.mIoU.get()
                FA, PD = self.PD_FA.get(self.val_img_count)
                if mean_IOU > 0.3:
                    self.is_convergent = True
                tbar.set_description('Epoch %d, test loss %.4f, mean_IoU: %.4f, PD: %.4f, FA: %.4f' % (epoch, losses.avg, mean_IOU, PD, FA))
            test_loss=losses.avg
        # save high-performance model
        if mean_IOU > self.best_iou:
            save_model(mean_IOU, self.best_iou, PD, self.best_PD, FA, self.best_PD_FA, self.save_dir, self.save_prefix,
                    self.train_loss, test_loss, recall, precision, epoch, self.model.state_dict())
            self.best_iou = max(self.best_iou, mean_IOU)
        if PD > self.best_PD:
            save_model(mean_IOU, self.best_iou, PD, self.best_PD, FA, self.best_PD_FA, self.save_dir, self.save_prefix,
                    self.train_loss, test_loss, recall, precision, epoch, self.model.state_dict())
            self.best_PD = max(self.best_PD, PD)
        if PD - FA > self.best_PD_FA:
            save_model(mean_IOU, self.best_iou, PD, self.best_PD, FA, self.best_PD_FA, self.save_dir, self.save_prefix,
                    self.train_loss, test_loss, recall, precision, epoch, self.model.state_dict())
            self.best_PD_FA = max(self.best_PD_FA, PD - FA)
        if self.use_ema:
            self._ema_swap_out()



def main(args):
    seed_pytorch(args.seed)
    trainer = Trainer(args)
    for epoch in range(args.start_epoch, args.epochs):
        trainer.training(epoch)
        trainer.testing(epoch)


if __name__ == "__main__":
    args = parse_args()
    main(args)





