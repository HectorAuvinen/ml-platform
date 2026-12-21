
import numpy as np
import matplotlib.pyplot as plt
import wandb

def plot_results(all_results, title, dataset, original_results=None):
    if dataset == "yelp":
        metrics = ['acc_avg', 'avg_ppl', 'acc_pronoun', 'acc_sentiment', 'acc_tense', 'dist1', 'dist2', 'dist3']
    elif dataset == "mixture":
        metrics = ['acc_avg', 'avg_ppl', 'acc_sentiment', 'acc_topic_cged', 'dist1', 'dist2', 'dist3']
    else:
        raise Exception("Dataset not supported")
    
    color_palette = ['lightcoral', 'lightblue', 'lightgreen', 'peachpuff', 'lightsteelblue', 'khaki', 'plum', 'salmon']
    method_names = list(all_results.keys())
    method_colors = {method: color_palette[i % len(color_palette)] for i, method in enumerate(method_names)}

    cols = 2
    rows = (len(metrics) + cols - 1) // cols  
    fig, axes = plt.subplots(rows, cols, figsize=(35, 8 * rows))  # Increased figsize for better spacing
    fig.suptitle(title, fontsize=20)
    
    bar_width = 0.4  # Adjust the bar width for spacing
    for idx, metric in enumerate(metrics):
        row, col = divmod(idx, cols)
        ax = axes[row, col] if rows > 1 else axes[col]
        
        if original_results and metric in original_results:
            orig_val = original_results[metric]
            ax.bar("Original", orig_val, color="lightgray", width=bar_width)
            ax.text("Original", orig_val, f"{orig_val:.3f}", ha="center")
        
        x_positions = []  # To adjust tick positions
        x_labels = []  # To set custom labels
        
        for i, (method_name, results) in enumerate(all_results.items()):
            if metric in results:
                mean_val, std_val = results[metric]
                x = i * 1.2  # Spread out bars more
                x_positions.append(x)
                x_labels.append(method_name)
                
                if method_name == "pretrained":
                    ax.axhline(y=mean_val, color='grey', linestyle='--')  # Highlight pretrained value
                    ax.text(ax.get_xlim()[0], mean_val, f"{mean_val:.2f} ± {std_val:.3f}", 
                            ha="left", fontweight="bold", fontsize=14, va='bottom')
                else:
                    color = method_colors[method_name]
                    ax.bar(x, mean_val, color=color, yerr=std_val, capsize=5, width=bar_width)
                    ax.text(x, mean_val + std_val * 0.1, f"{mean_val:.2f} ± {std_val:.3f}", 
                            ha="center", fontweight="bold", fontsize=14, va='bottom',rotation=45)
        
        ax.set_title(metric)
        ax.set_ylim(bottom=0)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=12)  # Rotate labels at 45 degrees
    
    for idx in range(len(metrics), rows * cols):
        if idx >= len(metrics):
            fig.delaxes(axes.flatten()[idx])

    plt.tight_layout()
    plt.show()
    
def compute_overall_means(datasets, to_skip=[]):
    """Compute overall mean for acc_avg, avg_ppl, dist1, dist2, and dist3."""
    combined_metrics = {}

    for dataset_name, method_runs in datasets.items():
        dataset_metrics = fetch_overall_wandb_runs(method_runs, dataset_name)
        # print(dataset_metrics)
        for method, metrics in dataset_metrics.items():
            if method in to_skip:
                continue
            if method not in combined_metrics:
                combined_metrics[method] = {'acc_avg': [], 'avg_ppl': [], 'dist1': [], 'dist2': [], 'dist3': []}
            
            combined_metrics[method]['acc_avg'].append(metrics['acc_avg'])
            combined_metrics[method]['avg_ppl'].append(metrics['avg_ppl'])
            combined_metrics[method]['dist1'].append(metrics['dist1'])
            combined_metrics[method]['dist2'].append(metrics['dist2'])
            combined_metrics[method]['dist3'].append(metrics['dist3'])

    overall_means = {method: {
        'mean_acc_avg': np.nanmean(data['acc_avg']),
        'mean_avg_ppl': np.nanmean(data['avg_ppl']),
        'mean_avg_dist_1': np.nanmean(data['dist1']),
        'mean_avg_dist_2': np.nanmean(data['dist2']),
        'mean_avg_dist_3': np.nanmean(data['dist3']),
    } for method, data in combined_metrics.items()}

    return overall_means

def plot_overall_means(overall_means, title="Overall Mean Metrics"):
    """Plot overall mean accuracy, perplexity, dist1, dist2, and dist3."""
    methods = list(overall_means.keys())
    mean_acc_avg = [overall_means[method]['mean_acc_avg'] for method in methods]
    mean_avg_ppl = [overall_means[method]['mean_avg_ppl'] for method in methods]
    mean_avg_dist1 = [overall_means[method]['mean_avg_dist_1'] for method in methods]
    mean_avg_dist2 = [overall_means[method]['mean_avg_dist_2'] for method in methods]
    mean_avg_dist3 = [overall_means[method]['mean_avg_dist_3'] for method in methods]

    color_palette = ['lightcoral', 'lightblue', 'lightgreen', 'peachpuff', 'lightsteelblue', 'khaki', 'plum', 'salmon']
    method_colors = {method: color_palette[i % len(color_palette)] for i, method in enumerate(methods)}

    # Adjust grid size for 5 plots
    fig, axes = plt.subplots(1, 5, figsize=(30, 7), gridspec_kw={'wspace': 0.4})
    fig.suptitle(title, fontsize=24)

    metrics = [
        ("Mean Accuracy (acc_avg)", mean_acc_avg, axes[0], "Accuracy (%)", 100),
        ("Mean Perplexity (avg_ppl)", mean_avg_ppl, axes[1], "Perplexity", max(mean_avg_ppl)),
        ("Mean Dist-1 (dist1)", mean_avg_dist1, axes[2], "Dist-1", max(mean_avg_dist1)),
        ("Mean Dist-2 (dist2)", mean_avg_dist2, axes[3], "Dist-2", max(mean_avg_dist2)),
        ("Mean Dist-3 (dist3)", mean_avg_dist3, axes[4], "Dist-3", max(mean_avg_dist3)),
    ]

    for title, values, ax, ylabel, ylim in metrics:
        bars = ax.bar(methods, values, color=[method_colors[method] for method in methods])
        ax.set_title(title, fontsize=18, pad=15)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_ylim(0, ylim * 1.1)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=12)
        ax.tick_params(axis='y', labelsize=12)
        for i, v in enumerate(values):
            ax.text(i, v + (ylim * 0.02), f"{v:.2f}", ha="center", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.show()

def fetch_wandb_runs(method_runs, dataset):
    """Fetch data from wandb"""
    for key in method_runs:
        method_runs[key] = ["HectorAuvinen/peft_mctg_eval/"+i for i in method_runs[key]]
    #"HectorAuvinen/peft_mctg_eval/"
    api = wandb.Api()
    api.entity = "hectorauvinen"
    api.project = "peft_mctg_eval"
    all_metrics = {}

    if dataset == "yelp":
        run_keys = ['acc_avg', 'avg_ppl', 'acc_pronoun', 'acc_sentiment', 'acc_tense', 'avg_ppl', 'dist1', 'dist2', 'dist3']
    elif dataset == "mixture":
        run_keys = ['acc_avg', 'avg_ppl', 'acc_sentiment', 'acc_topic_cged', 'dist1', 'dist2', 'dist3']
    else:
        raise Exception("Dataset not supported")

    for method_name, run_ids in method_runs.items():
        method_metrics = []
        for run_id in run_ids:
            run_url = f"hectorauvinen/peft_mctg_eval/{run_id}"
            run = api.run(run_url)
            metrics = {key: run.summary.get(key, np.nan) for key in run_keys}
            for key in metrics:
                if key in ['acc_avg','acc_pronoun', 'acc_sentiment', 'acc_tense', 'acc_topic_cged']:
                    metrics[key] = metrics[key] * 100
            # print(metrics)
            method_metrics.append(metrics)

        all_metrics[method_name] = aggregate_run_data(method_metrics)

    return all_metrics


def fetch_overall_wandb_runs(method_runs, dataset):
    """Fetch data from wandb"""
    api = wandb.Api()
    api.entity = "hectorauvinen"
    api.project = "peft_mctg_eval"
    all_metrics = {}

    run_keys = ['acc_avg', 'avg_ppl','dist3','dist2','dist1']
    for method_name, run_ids in method_runs.items():
        method_metrics = []
        for run_id in run_ids:
            run_url = f"hectorauvinen/peft_mctg_eval/{run_id}"
            run = api.run(run_url)
            metrics = {key: run.summary.get(key, np.nan) for key in run_keys}

            metrics['acc_avg'] *= 100
            method_metrics.append(metrics)

        all_metrics[method_name] = aggregate_overall_run_data(method_metrics)

    return all_metrics

def aggregate_run_data(run_data):
    """Calculate mean and std deviation"""
    metrics = {}
    # print("run_data",run_data)
    for key in run_data[0].keys():
        values = [run.get(key, np.nan) for run in run_data]
        mean_val = np.nanmean(values)
        std_val = np.nanstd(values)
        metrics[key] = (mean_val, std_val)
    
    return metrics


def aggregate_overall_run_data(run_data):
    metrics = {}
    for key in run_data[0].keys():
        values = [run.get(key, np.nan) for run in run_data]
        mean_val = np.nanmean(values)
        metrics[key] = mean_val
    return metrics