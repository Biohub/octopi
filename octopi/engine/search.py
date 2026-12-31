from monai.metrics import ConfusionMatrixMetric
from mlflow.tracking import MlflowClient
from octopi.engine import trainer
from octopi.models import common
import torch, mlflow, optuna, gc
from octopi.utils import io

# --------------------------
# Run Model Search
# --------------------------

class ModelExplorer:
    def __init__(self, data_generator, model_type="Unet", output='explore_results'):
        """
        Class to handle model creation, training, and optimization.

        Args:
            data_generator (object): Data generator object containing dataset properties.
            model_type (str): Type of model to build ("UNet", "AttentionUnet").
            output (str): Directory to save output results.
        """

        # Member variables
        self.data_generator = data_generator
        self.Nclasses = data_generator.Nclasses
        self.model_type = model_type
        self.output = output               
        self.device = None
        self.model = None
        self.loss_function = None
        self.metrics_function = None
        self.sampling = None
        self.walltime_event = None

    def my_build_model(self, trial):
        """Builds and initializes a model based on Optuna-suggested parameters."""
       
        # Build the model
        self.model_builder = common.get_model(self.model_type)
        self.model_builder.bayesian_search(trial, self.Nclasses)
        self.model = self.model_builder.model.to(self.device)
        self.config = self.model_builder.config

        # Define loss function (wrap with DeepSupervisionLoss if needed)
        self.loss_function = common.get_loss_function(trial)
        self.loss_function = common.wrap_loss_for_ds(self.loss_function, self.config)

        # Define metrics
        self.metrics_function = ConfusionMatrixMetric(
            include_background=False,
            metric_name=["recall", "precision", "f1 score"],
            reduction="none"
        )

        # Sample crop size and num_samples
        # SwinUNETR requires spatial dims divisible by 2**5 = 32
        # SwinUNETR also needs tighter crop/num_samples limits to fit on 32GB GPUs
        if self.model_type == "SwinUNETR":
            sizes = [64, 96, 128]
            num_samples_choices = [4, 8, 16]
            val_batch_size = 4
        elif self.model_type == "DynUNet":
            # 48 GB GPU budget. Empirical OOM data on a 47.65 GB A6000:
            #   crop=112, ns=8, 3stage_s22 → OOM at ~11.2M voxels.
            # crop=128 has no combinations that fit at 48 GB so it is excluded.
            # _enforce_dynunet_memory_budget prunes the residual oversized combos
            # (e.g. crop=112 ns=8, crop=96 ns=16 on 4-stage topologies).
            sizes = [64, 80, 96, 112]
            num_samples_choices = [4, 8, 16]
            val_batch_size = 16
        else:
            sizes = [64, 80, 96, 112, 128, 144, 160]
            num_samples_choices = [4, 8, 16, 24, 32, 48]
            val_batch_size = 64
        self.sampling = {
            'crop_size': trial.suggest_categorical("crop_size", sizes),
            'num_samples': trial.suggest_categorical("num_samples", num_samples_choices),
            'val_batch_size': val_batch_size,
        }
        self.config['dim_in'] = self.sampling['crop_size']

    def _define_optimizer(self, trial):
        # Define optimizer
        lr0 = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-4, 1e-2, log=True)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr0, weight_decay=wd)

    def _train_model(self, trial, model_trainer, epochs, val_interval, crop_size, num_samples, val_batch_size, best_metric):
        """Handles model training and error handling."""
        try:
            results = model_trainer.train(
                self.data_generator,
                model_save_path=None,
                crop_size=crop_size,
                max_epochs=epochs,
                val_interval=val_interval,
                my_num_samples=num_samples,
                val_batch_size=val_batch_size,
                best_metric=best_metric,
                verbose=False,
                trial=trial
            )
            return results['best_metric']

        except optuna.TrialPruned:
            # Re-raise so run_one_trial / gpu_worker_loop can tell(trial, state=PRUNED)
            raise
        except torch.cuda.OutOfMemoryError:
            print(f"[Trial Failed] OOM Error for model={model_trainer.model}, crop_size={crop_size}, num_samples={num_samples}")
            trial.set_user_attr("out_of_memory", True)
            raise
        except Exception as e:
            # Re-raise so run_one_trial / gpu_worker_loop can tell(trial, state=FAIL).
            # Do not convert to TrialPruned (e.g. MLflow "database is locked" should be FAIL).
            print(f"[Trial Failed] Unexpected error: {e}")
            trial.set_user_attr("error", str(e))
            raise        

    def objective(self, trial, epochs, device, val_interval=15, best_metric="avg_f1"):
        """Runs the full training process for a given trial."""

        # Set device
        self.device = device
        
        # Set a unique run name for each trial
        trial_num = f"trial_{trial.number:03d}"

        # Start MLflow run
        with mlflow.start_run(run_name=trial_num):
            
            # Build model
            self.my_build_model(trial)

            # Create trainer
            self._define_optimizer(trial)
            model_trainer = trainer.ModelTrainer(
                self.model, self.device, self.loss_function, 
                self.metrics_function, self.optimizer
            )
            model_trainer.walltime_event = self.walltime_event

            # Train model and evaluate score
            score = self._train_model(
                trial, model_trainer, epochs, val_interval,
                self.sampling['crop_size'], self.sampling['num_samples'],
                self.sampling['val_batch_size'], best_metric)

            # Save best model
            self._save_best_model(trial, model_trainer, score)

            # Cleanup
            self.cleanup(model_trainer, trial)

        return score

    def get_best_score(self, trial):
        """Retrieve the best score from the trial."""
        try:
            return trial.study.best_value
        except ValueError:
            return -float('inf')

    def _save_best_model(self, trial, model_trainer, score):
        """Saves the best model if it improves upon previous scores."""
        best_score_so_far = self.get_best_score(trial)
        if score > best_score_so_far:
            model_trainer.best_trial = trial.number
            torch.save(model_trainer.best_weights, f'{self.output}/best_model.pth')
            io.save_parameters_to_yaml(self.model_builder, model_trainer, self.data_generator, 
                                    f'{self.output}/model_config.yaml')            

    def cleanup(self, model_trainer, trial):
        """Handles cleanup of resources."""

        # Log training parameters
        params = {
            'model': self.model_builder.get_model_parameters(),
            'optimizer': io.get_optimizer_parameters(model_trainer)
        }    
        mlflow.log_params(io.flatten_params(params))
        mlflow.set_tags({
            "study_name": trial.study.study_name,
            "trial_number": str(trial.number),
        })
    
        # Delete the trainer and optimizer objects
        del model_trainer, self.optimizer

        # If the model object holds GPU memory, delete it explicitly and set it to None
        if hasattr(self, "model"):
            del self.model
            self.model = None

        # Optional: If your model_builder or other objects hold GPU references, delete them too
        if hasattr(self, "model_builder"):
            del self.model_builder
            self.model_builder = None

        # Clear the CUDA cache and force garbage collection
        torch.cuda.empty_cache()
        gc.collect()        
