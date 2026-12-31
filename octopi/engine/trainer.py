from octopi.utils import visualization_tools as viz
from monai.inferers import sliding_window_inference
from octopi.engine.train_helper import auto_amp
from octopi.utils import stopping_criteria
import torch, os, mlflow, re, optuna, time
from contextlib import nullcontext
from monai.transforms import AsDiscrete
from monai.data import decollate_batch
import torch_ema as ema
from tqdm import tqdm 
import numpy as np

# Not Ideal, but Necessary if Class is Missing From Dataset
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

class ModelTrainer:

    def __init__(self,
                 model,
                 device,
                 loss_function,
                 metrics_function,
                 optimizer,
                 use_ema: bool = True):

        self.model = model
        self.device = device
        self.loss_function = loss_function
        self.metrics_function = metrics_function
        self.optimizer = optimizer

        # Default F-Beta Value
        self.beta = 2
        self.overlap = 0.5
        self.sw_bs = 4
        self.class_weights_dict = None  # optional {name: weight} from copick config

        # Initialize EMAHandler for the model
        self.ema_experiment = use_ema
        if self.ema_experiment:
            self.ema_handler = ema.ExponentialMovingAverage(self.model.parameters(), decay=0.995)

        # Mixed precision: bf16 on Ampere+, fp16+GradScaler on Volta/Turing, off otherwise.
        self.amp_enabled, self.amp_dtype, self.scaler = auto_amp(self.device)

        # Let TF32 accelerate fp32 matmuls on Ampere+, and let cuDNN pick the
        # fastest conv algorithm for this input shape (shapes are fixed here
        # since we crop to a constant patch size).
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True

        # Initialize Figure and Axes for Plotting
        self.fig = None; self.axs = None

        # Initialize Best Weights and Trial for Model Exploration
        self.best_weights, self.best_trial = None, None
        self.walltime_event = None 

    def stop_requested(self):
        """
        Check if a stop has been requested via walltime event.
        """
        return self.walltime_event is not None and self.walltime_event.is_set()

    def train_update(self):
        """
        Train the model for one epoch.
        """
        step = 0
        epoch_loss = 0
        self.model.train()
        for batch_data in self.train_loader:
            step += 1
            inputs = batch_data["image"].to(self.device, non_blocking=True)  # [B, C, H, W, D]
            labels = batch_data["label"].to(self.device, non_blocking=True)  # [B, C, H, W, D]
            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                outputs = self.model(inputs)
                # Deep supervision: DynUNet returns (B, 1+N, C, ...) stacked
                # tensor, SegResNetDS returns list[Tensor].  Unbind DynUNet's
                # output into a list so DeepSupervisionLoss handles both.
                if isinstance(outputs, torch.Tensor) and outputs.dim() == 6:
                    outputs = list(torch.unbind(outputs, dim=1))
                loss = self.loss_function(outputs, labels)

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            # Update EMA weights
            if self.ema_experiment:
                self.ema_handler.update()

            # Update running epoch loss
            epoch_loss += loss.item()
        
        # Compute and log average epoch loss
        epoch_loss /= step
        return epoch_loss

    @torch.no_grad()
    def validate_update(self):
        """
        Validate with full-volume sliding-window inference so the metric matches
        inference-time behavior (overlap + Gaussian blending). Scoring independent,
        zero-padded patches instead systematically underestimates F1 by splitting
        particles at patch boundaries and losing edge context.

        Memory: patch compute runs on self.device, but only sw_batch_size ROI
        windows are resident there at once — the full volume never lands on the
        GPU. The blended output is assembled on the CPU in the autocast dtype
        (bf16/fp16), so the host buffer is a single 2-byte (Nclass, D, H, W)
        volume, then upcast to fp32 only for the loss/metric math.
        """
        self.model.eval()
        val_loss = 0
        n_batches = 0

        out_device = torch.device("cpu")
        amp_ctx = (
            torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)
            if self.amp_enabled else nullcontext()
        )

        for val_data in self.val_loader:
            # Keep the full volume on CPU; sliding_window_inference ships only
            # ROI windows to sw_device, bounding GPU memory by sw_batch_size.
            batch_in  = val_data["image"]
            batch_lbl = val_data["label"]

            # Validation window with a 128³ floor (grows with crop_size if larger).
            # A 3D U-Net is fully convolutional, so it accepts a window larger
            # than the crop it trained on; 128 is divisible by 32 (safe for
            # SwinUNETR).
            roi = max(128, self.crop_size)
            with amp_ctx:
                batch_out = sliding_window_inference(
                    inputs=batch_in,
                    roi_size=(roi, roi, roi),
                    sw_batch_size=self.sw_bs,
                    predictor=self.model,
                    overlap=self.overlap,
                    mode="gaussian",
                    sw_device=self.device,   # window compute
                    device=out_device,       # output assembly (CPU)
                )

            # Upcast the 2-byte assembly buffer to fp32 for stable loss/metric math.
            batch_out = batch_out.float()

            loss = self.loss_function(batch_out, batch_lbl)
            val_loss += loss.item()
            n_batches += 1

            m_out = [self.post_pred(i) for i in decollate_batch(batch_out)]
            m_lbl = [self.post_label(i) for i in decollate_batch(batch_lbl)]
            self.metrics_function(y_pred=m_out, y=m_lbl)

            del batch_in, batch_lbl, batch_out, m_out, m_lbl

        metric_values = self.metrics_function.aggregate(reduction='mean_batch')
        val_loss /= max(n_batches, 1)
        metric_values.append(val_loss)
        return metric_values

    def train(
        self,
        data_load_gen,
        model_save_path: str = 'results',
        my_num_samples: int = 15,
        crop_size: int = 96,
        max_epochs: int = 100,
        val_interval: int = 15,
        val_batch_size: int = 64,
        lr_scheduler_type: str = 'cosine',
        best_metric: str = 'avg_f1',
        verbose: bool = False,
        trial: optuna.trial.Trial = None
    ):

        # best lr scheduler options are cosine or reduce
        self.warmup_epochs = 5
        self.warmup_lr_factor = 0.1
        self.min_lr = 1e-6

        # Store training parameters
        self.max_epochs = max_epochs
        self.crop_size = crop_size
        self.num_samples = my_num_samples
        self.val_interval = val_interval
        self.use_mlflow = trial # if model exploration call, use mlflow logging

        # Create Save Folder if It Doesn't Exist
        if model_save_path: os.makedirs(model_save_path, exist_ok=True)  

        # Get number of classes and create results dictionary
        Nclass = data_load_gen.Nclasses
        self.class_names = data_load_gen.class_names
        self.create_results_dictionary(Nclass)

        # Build class weight tensor (one weight per non-background class, in class order)
        if self.class_weights_dict is not None:
            self.class_weights = torch.tensor(
                [float(self.class_weights_dict.get(name, 1)) for name in self.class_names],
                dtype=torch.float32
            )
        else:
            self.class_weights = None  

        # Resolve the best metric
        self.best_metric = self.resolve_best_metric(best_metric)

        # Stopping Criteria
        self.stopping_criteria = stopping_criteria.EarlyStoppingChecker(monitor_metric=self.best_metric, val_interval=val_interval)            

        # Post-processing transforms
        self.post_pred = AsDiscrete(argmax=True, to_onehot=Nclass)
        self.post_label = AsDiscrete(to_onehot=Nclass)                             

        # Produce Dataloaders for the First Training Iteration
        self.train_loader, self.val_loader = data_load_gen.create(
            crop_size=crop_size, num_samples=my_num_samples,
            val_batch_size=val_batch_size
        )
        self.train_ds = getattr(data_load_gen, "train_ds", None)
        self.input_dim = data_load_gen.input_dim

        # Save the original learning rate
        original_lr = self.optimizer.param_groups[0]['lr']
        self.lr0 = original_lr
        self.load_learning_rate_scheduler(lr_scheduler_type)

        # Check if the training dataset has smart caching
        is_smartcache = ( hasattr(self.train_ds, "start") )
        if is_smartcache: self.train_ds.start()

        # Initialize tqdm around the epoch loop
        try:
            for epoch in tqdm(range(max_epochs), desc=f"Training on GPU: {self.device}", unit="epoch"):

                # Update the cache for the training dataset
                if is_smartcache: self.train_ds.update_cache()

                # Check for external stop request (e.g., walltime)
                if self.stop_requested():
                    tqdm.write("Stop requested via walltime event. Ending training loop.")
                    break

                # Compute and log average epoch loss           
                epoch_loss = self.train_update()

                # Check for NaN in the loss
                if self.stopping_criteria.should_stop_training(epoch_loss):
                    tqdm.write(f"Training stopped early due to {self.stopping_criteria.get_stopped_reason()}")
                    break

                current_lr = self.optimizer.param_groups[0]['lr']
                self.my_log_metrics( metrics_dict={"loss": epoch_loss}, curr_step=epoch + 1 )
                self.my_log_metrics( metrics_dict={"learning_rate": current_lr}, curr_step=epoch + 1 )                        

                # Validation and metric logging
                if (epoch + 1) % val_interval == 0 or (epoch + 1) == max_epochs:
                    if verbose:
                        tqdm.write(f"Epoch {epoch + 1}/{max_epochs}, avg_train_loss: {epoch_loss:.4f}")

                    # Check for external stop request (e.g., walltime)
                    if self.stop_requested():
                        tqdm.write("Stop requested via walltime event. Ending training loop.")
                        break

                    # Validate the Model with or without EMA
                    if self.ema_experiment:
                        with self.ema_handler.average_parameters():
                            metric_values = self.validate_update()
                    else:
                        metric_values = self.validate_update()

                    # Log all metrics
                    self.my_log_metrics( metrics_dict=metric_values, curr_step=epoch + 1 )

                    # Update tqdm description        
                    if verbose:
                        (avg_f1, avg_recall, avg_precision) = (self.results['avg_f1'][-1][1], 
                                                            self.results['avg_recall'][-1][1], 
                                                            self.results['avg_precision'][-1][1])
                        tqdm.write(f"Epoch {epoch + 1}/{max_epochs}, avg_f1_score: {avg_f1:.4f}, "
                                     f"avg_recall: {avg_recall:.4f}, avg_precision: {avg_precision:.4f}")

                    # Reset metrics function
                    self.metrics_function.reset()

                    # Save the best model
                    curr_val = self.results[self.best_metric][-1][1]
                    if curr_val > self.results["best_metric"]:
                        self.results["best_metric"] = curr_val
                        self.results["best_metric_epoch"] = epoch + 1  

                        # Read Model Weights and (optionally) Save
                        if self.ema_experiment:
                            with self.ema_handler.average_parameters():
                                self.save_model(model_save_path)
                        else:
                            self.save_model(model_save_path)
                        if verbose:
                            tqdm.write(f'Saving model at Epoch: {epoch + 1} with {self.best_metric}: {curr_val:.4f}')  

                    # Report/prune right after a validation step
                    if trial:
                        trial.report(curr_val, step=epoch + 1)
                        if trial.should_prune():
                            raise optuna.TrialPruned()
                    else: # Local Training Call
                        # Save convergence plots
                        self.fig, self.axs = viz.plot_training_results(
                            self.results, 
                            self.class_names,
                            save_plot=os.path.join(model_save_path, "net_train_history.png"), 
                            fig=self.fig, 
                            axs=self.axs)                

                    # After Validation Metrics are Logged, Check for Early Stopping
                    if self.stopping_criteria.should_stop_training(epoch_loss, results=self.results, check_metrics=True):
                        tqdm.write(f"Training stopped early due to {self.stopping_criteria.get_stopped_reason()}")
                        break

                    # Check for external stop request (e.g., walltime)
                    if self.stop_requested():
                        tqdm.write("Stop requested via walltime event. Ending training loop.")
                        break

                # Run the learning rate scheduler
                early_stop = self.run_scheduler(epoch, lr_scheduler_type, self.best_metric)
                if early_stop:
                    break
        finally:
            if is_smartcache: self.train_ds.shutdown()

        return self.results

    def load_learning_rate_scheduler(self, type: str = 'cosine'):
        """
        Initialize and return the learning rate scheduler based on the given type.
        """
        # Configure learning rate scheduler based on the type
        if type == "cosine":
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.max_epochs, eta_min=self.min_lr )
        elif type == "onecyle":
            max_lr = self.lr0
            steps_per_epoch = len(self.train_loader)
            self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=max_lr, epochs=self.max_epochs, steps_per_epoch=steps_per_epoch )
        elif type == "reduce":
            mode = "min"
            patience = 3
            factor = 0.5
            self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode=mode, patience=patience, factor=factor )
        elif type == 'exponential':
            gamma = 0.9
            self.lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(
                self.optimizer, gamma=gamma)
        else:
            raise ValueError(f"Unsupported scheduler type: {type}")

    def run_scheduler(
        self, 
        epoch: int,
        type: str,
        best_metric: str
        ):
        """
        Manage the learning rate scheduler, including warm-up and normal scheduling.
        """
        # Apply warm-up logic
        if (epoch + 1) <= self.warmup_epochs:
            scale = (epoch + 1) / self.warmup_epochs
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.lr0 * (0.1 + 0.9 * scale)  # 10% -> 100% over warmup
            return False # Continue training
            # for param_group in self.optimizer.param_groups:
            #     param_group['lr'] = original_lr * self.warmup_lr_factor
            # return False  # Continue training

        # Step the scheduler
        eval_epoch = (epoch + 1) % self.val_interval == 0
        if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) and eval_epoch:
            metric_value = self.results['val_loss'][-1][1]
            self.lr_scheduler.step(metric_value)
        else: # Step for other schedulers
            self.lr_scheduler.step() 

        # Check learning rate for early stopping
        current_lr = self.optimizer.param_groups[0]['lr']
        if current_lr < self.min_lr and type != 'onecycle':
            print(f"Early stopping triggered at epoch {epoch + 1} as learning rate fell below {self.min_lr}.")
            return True  # Indicate early stopping

        return False  # Continue training
        
    def save_model(self, output: str):
        """
        Save Model to output path
        """
        # Grab weights, deep copy to CPU
        sd = self.model.state_dict()
        self.best_weights = {k: v.detach().cpu().clone() for k, v in sd.items()}

        # Write to disk if Single Model Training Job
        if output: torch.save(self.best_weights, os.path.join(output, "best_model.pth"))

    def create_results_dictionary(self, Nclass: int):
        """
        Create the Dictionary that stores all the intermediate results.
        """
        self.results = {
            'loss': [],
            'val_loss': [],
            'avg_f1': [],
            'avg_recall': [],
            'avg_precision': [],
            'avg_fbeta': [],
            'best_metric': -1,  # Initialize as None or a default value
            'best_metric_epoch': -1
        }

        for i in range(Nclass-1):
            self.results[f'fbeta_class{i+1}'] = []
            self.results[f'f1_class{i+1}'] = []
            self.results[f'recall_class{i+1}'] = []
            self.results[f'precision_class{i+1}'] = []

        self.metric_names = self.results.keys()

    def _map_class_to_name(self, metric_name: str) -> str:
        """
        Replace class indices in metric names with class names for logging.
        Example: f1_class2 -> f1_ribosome (if class_names[1] == 'ribosome')
        """
        m = re.search(r"_class(\d+)", metric_name)
        if not m:
            return metric_name

        class_idx_1based = int(m.group(1))
        class_idx_0based = class_idx_1based - 1

        if 0 <= class_idx_0based < len(self.class_names):
            class_name = self.class_names[class_idx_0based]

            # replace only the "classN" token (not the whole metric)
            return metric_name.replace(f"class{class_idx_1based}", class_name)

        return metric_name          

    def my_log_metrics(
        self,
        metrics_dict: dict,
        curr_step: int,
        n_retries: int = 15,
        wait_time: int = 5, # seconds
        ):
        """
        Log metrics to the results dictionary and (optionally) MLflow/client.
        """

        # If metrics_dict contains multiple elements (e.g., recall, precision, f1), process them
        if len(metrics_dict) > 1:

            # Extract individual metrics 
            # (assume metrics_dict contains recall, precision, f1, val_loss in sequence)
            recall, precision, f1s, val_loss = metrics_dict[0], metrics_dict[1], metrics_dict[2], metrics_dict[3]

            # Log per-class metrics
            metrics_to_log = {}
            for i, (rec, prec, f1) in enumerate(zip(recall, precision, f1s)):
                metrics_to_log[f"recall_class{i+1}"] = rec.item()
                metrics_to_log[f"precision_class{i+1}"] = prec.item()
                metrics_to_log[f"f1_class{i+1}"] = f1.item()
                metrics_to_log[f"fbeta_class{i+1}"] = self.fbeta(prec, rec).item()

            # Prepare average metrics
            metrics_to_log["avg_recall"] = recall.mean().cpu().item()
            metrics_to_log["avg_precision"] = precision.mean().cpu().item()
            metrics_to_log["avg_f1"] = f1s.mean().cpu().item()
            fbeta_per_class = self.fbeta(precision, recall)
            if self.class_weights is not None:
                w = self.class_weights.to(fbeta_per_class.device)
                avg_fbeta = (fbeta_per_class * w).sum() / w.sum()
            else:
                avg_fbeta = fbeta_per_class.mean()
            metrics_to_log["avg_fbeta"] = avg_fbeta.cpu().item()
            metrics_to_log['val_loss'] = val_loss

            # Update metrics_dict for further logging
            metrics_dict = metrics_to_log

        # Log all metrics (per-class and average metrics)
        for metric_name, value in metrics_dict.items():
            if metric_name not in self.results:
                self.results[metric_name] = []
            self.results[metric_name].append((curr_step, value))          

        # Log to MLflow or client (best-effort: retry on lock, then continue trial on failure)
        if self.use_mlflow:
            for metric_name, value in metrics_dict.items():
                metric_name = self._map_class_to_name(metric_name)
                last_err = None
                for attempt in range(n_retries):
                    try:
                        mlflow.log_metric(metric_name, value, step=curr_step)
                        break
                    except Exception as e:
                        last_err = e
                        if attempt < n_retries - 1:
                            time.sleep(wait_time)
                else:
                    warnings.warn(
                        f"MLflow log_metric failed after retries (trial continues): {last_err}",
                        UserWarning,
                        stacklevel=2,
                    )

    def fbeta(self, precision, recall):
        """
        Calculate the F-Beta score given precision and recall.
        """

        # Handle division by zero
        numerator = (1 + self.beta**2) * (precision * recall)
        denominator = (self.beta**2 * precision) + recall
        
        # Use torch.where to handle zero cases
        result = torch.where(
            denominator > 0,
            numerator / denominator,
            torch.zeros_like(precision)
        )
        return result 

    # Example input: best_metric = 'fBeta2_class3' or 'fBeta1' or 'f1_class2'
    def resolve_best_metric(self, best_metric):
        """
        Resolve the best metric string to match the keys in the results dictionary.
        """

        fbeta_pattern = r"^fBeta(\d+)(?:_class(\d+))?$"  # Matches fBetaX or fBetaX_classY
        match = re.match(fbeta_pattern, best_metric)

        if match:
            self.beta = int(match.group(1))  # Extract beta value
            class_part = match.group(2)
            if class_part:
                best_metric = f'fbeta_class{class_part}'  # fBeta2_class3 → fbeta_class3
            else:
                best_metric = 'avg_fbeta'  # fBeta2 → avg_fbeta

        elif best_metric in self.metric_names:
            pass  # It's already a valid metric in the results dict

        else:
            print(f"'{best_metric}' is not a valid metric. Defaulting to 'avg_f1'.\n")
            best_metric = 'avg_f1'

        return best_metric
    
