"""
Run only missing disturbance study experiments
"""
import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.config import Config
from utils.history import History
from main_nmpc import run
from utils.logger import get_logger

logger = get_logger(__name__)

# Missing configurations identified
MISSING_EXPERIMENTS = [
    {
        'scenario': 'sc_carla_town_03_straight_0#010_10',
        'mode': 'simulation',
        'label': 'input_small_gaussian',
        'description': 'Input: Small Gaussian (σ=0.05)',
        'config': {
            'enabled': True,
            'type': 'gaussian',
            'magnitude': 0.05,
            'apply_to': 'input'
        }
    },
    {
        'scenario': 'sc_carla_town_03_straight_0#010_10',
        'mode': 'carla',
        'label': 'output_gaussian',
        'description': 'Output: Gaussian measurement noise (σ=0.05)',
        'config': {
            'enabled': True,
            'type': 'gaussian',
            'magnitude': 0.05,
            'apply_to': 'output'
        }
    },
    {
        'scenario': 'sc_carla_town_03_straight_0#010_10',
        'mode': 'carla',
        'label': 'both_gaussian',
        'description': 'Both: Input + Output Gaussian (σ=0.05)',
        'config': {
            'enabled': True,
            'type': 'gaussian',
            'magnitude': 0.05,
            'apply_to': 'both'
        }
    },
    {
        'scenario': 'sc_carla_town_03_roundabout_0#010_10',
        'mode': 'carla',
        'label': 'output_gaussian',
        'description': 'Output: Gaussian measurement noise (σ=0.05)',
        'config': {
            'enabled': True,
            'type': 'gaussian',
            'magnitude': 0.05,
            'apply_to': 'output'
        }
    },
    {
        'scenario': 'sc_carla_town_03_roundabout_0#010_10',
        'mode': 'carla',
        'label': 'both_gaussian',
        'description': 'Both: Input + Output Gaussian (σ=0.05)',
        'config': {
            'enabled': True,
            'type': 'gaussian',
            'magnitude': 0.05,
            'apply_to': 'both'
        }
    },
]

def compute_disturbance_metrics(history, disturbance_config):
    """Compute disturbance rejection metrics from history."""
    x = history.x[:, 0, :]
    u = history.u[:, 0, :]
    p_x = history.p_x[:, 1, :]

    position_error = np.linalg.norm(x[0:2, :] - p_x[0:2, :], axis=0)
    
    if p_x.shape[0] > 3:
        velocity_error = np.abs(x[3, :] - p_x[3, :])
    else:
        velocity_error = np.zeros_like(position_error)

    control_effort = np.mean(np.linalg.norm(u, axis=0))

    noise_magnitude = disturbance_config.get('magnitude', 0.0)
    if noise_magnitude > 0:
        iss_gain = np.max(position_error) / noise_magnitude
    else:
        iss_gain = 0.0

    steady_state_error = np.median(position_error[-50:]) if len(position_error) > 50 else np.median(position_error)
    peak_idx = np.argmax(position_error)
    threshold = 2 * steady_state_error

    recovery_indices = np.where(position_error[peak_idx:] < threshold)[0]
    if len(recovery_indices) > 0:
        recovery_time = recovery_indices[0] * 0.1
    else:
        recovery_time = np.inf

    metrics = {
        'mean_tracking_error': float(np.mean(position_error)),
        'max_tracking_error': float(np.max(position_error)),
        'std_tracking_error': float(np.std(position_error)),
        'mean_velocity_error': float(np.mean(velocity_error)),
        'max_velocity_error': float(np.max(velocity_error)),
        'control_effort': float(control_effort),
        'iss_gain_estimate': float(iss_gain),
        'recovery_time': float(recovery_time),
        'trajectory_length': int(x.shape[1]),
        'bounded_deviation': bool(recovery_time < np.inf and iss_gain < 50),
    }

    return metrics


if __name__ == '__main__':
    import numpy as np
    
    logger.info("")
    logger.info("="*70)
    logger.info("RUNNING MISSING DISTURBANCE STUDY EXPERIMENTS")
    logger.info("="*70)
    logger.info(f"  Missing experiments: {len(MISSING_EXPERIMENTS)}")
    logger.info("="*70)
    
    results = []
    
    for exp in MISSING_EXPERIMENTS:
        scenario = exp['scenario']
        mode = exp['mode']
        dist_label = exp['label']
        dist_desc = exp['description']
        dist_config = exp['config']
        
        logger.info("")
        logger.info(f"Testing: {scenario} / {mode} / {dist_label}")
        logger.info(f"  {dist_desc}")
        
        config_path = f'config/sc_carla_town_03#/{scenario}.yaml'
        config = Config(config_path)
        N = config.data['NMPC.internals']['N']
        nstates = config.data['NMPC.internals']['nstates']
        ncontrols = config.data['NMPC.internals']['ncontrols']
        
        label = f"{scenario}_{dist_label}_{mode}"
        
        try:
            success = run(
                config,
                label=label,
                mode=mode,
                disturbance_config=dist_config
            )

            if not success:
                logger.warning(f"  [FAIL] Run failed")
                continue

            history = History(N, nstates, ncontrols)
            history.load(scenario, label=label)

            metrics = compute_disturbance_metrics(history, dist_config)

            result = {
                'scenario': scenario,
                'mode': mode,
                'disturbance_label': dist_label,
                'disturbance_description': dist_desc,
                'disturbance_type': dist_config['type'],
                'disturbance_magnitude': dist_config['magnitude'],
                'apply_to': dist_config['apply_to'],
            }
            result.update(metrics)
            results.append(result)

            logger.info(f"  [OK] Completed")
            logger.info(f"    Tracking error: {metrics['mean_tracking_error']:.3f} m")
            logger.info(f"    ISS gain: {metrics['iss_gain_estimate']:.2f}")

        except Exception as e:
            logger.error(f"  [FAIL] Error: {e}")
            import traceback
            traceback.print_exc()
    
    # Append to existing results
    if results:
        new_df = pd.DataFrame(results)
        existing_df = pd.read_csv('results/iss_disturbance/iss_disturbance_results.csv')
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        combined_df.to_csv('results/iss_disturbance/iss_disturbance_results.csv', index=False)
        logger.info("")
        logger.info(f"[OK] Appended {len(results)} new experiments to results")
        logger.info(f"  Total experiments now: {len(combined_df)}")
    else:
        logger.error("No new experiments completed!")
    
    logger.info("")
    logger.info("="*70)
    logger.info("MISSING EXPERIMENTS RUN COMPLETE")
    logger.info("="*70)
