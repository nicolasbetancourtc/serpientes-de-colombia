from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import re

import io
from pathlib import Path

from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


def cf_matrix(predictions, label_encoder, dataset):
    label_order = list(label_encoder.keys())

    cm = confusion_matrix(
        predictions['label'],
        predictions['prediction'],
        labels=label_order
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_order
    )

    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, cmap='Blues', xticks_rotation=45)
    ax.set_title(f"Confusion Matrix {dataset}")

    return fig

def loss_history_plot(loss_history):
    loss_history=loss_history.groupby(['set','epoch']).agg(loss=('loss','mean')).reset_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    for set_type in ['train', 'validation']:
        subset = loss_history[loss_history['set'] == set_type]
        ax.plot(subset['epoch'], subset['loss'], label=set_type)
    ax.set_title(f'Loss History')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    return fig
def get_sample_predictions(predictions, sample_size):
    # Shuffle dataset
    predictions['classification_status']=np.where(predictions['label']==predictions['prediction'],'TP','FN')
    predictions=predictions.sample(frac=1)



    # Take a random sample of size {sample_size} within each label X correctly/incorrectly classified group.
    sample_predictions_1=predictions[predictions.groupby(['label','classification_status'])['label'].transform('rank', method='first')<=sample_size]

    # label!=prediction is both, a FN and a FP depending on the label of interest.
    # In sample_predictions_1 the label of interest is the column "label" thus a FN
    # In sample_prediction_2 the label of interest is the column "prediction" thus a FP
    sample_predictions_2=predictions[predictions['label']!=predictions['prediction']]
    sample_predictions_2=sample_predictions_2[sample_predictions_2.groupby(['prediction'])['prediction'].transform('rank', method='first')<=sample_size]
    sample_predictions_2['classification_status']='FP'

    

    sample_predictions_2['folder']=sample_predictions_2['prediction']
    sample_predictions_1['folder']=sample_predictions_1['label']

    sample_predictions=pd.concat([sample_predictions_1,
                                sample_predictions_2]
                            )
    return sample_predictions




def save_sample_predictions_gradcam(
    sample_predictions,
    model,
    transform_parameters,
    device,
    label_encoder,
   
):
    

    model.eval()
    model.to(device)

    # ResNet-specific target layer
    target_layers = [model.layer4[-1]]

    resize=transforms.Resize( tuple(transform_parameters["image_size"]))   
    validation_transform = transforms.Compose([
        resize,
        transforms.ToTensor(),
        transforms.Normalize(
                mean=transform_parameters["normalization"]["mean"],
                std=transform_parameters["normalization"]["std"]
            )
    ])

    with GradCAM(
        model=model,
        target_layers=target_layers
    ) as cam:

        for _, row in sample_predictions.iterrows():

            # Load original image
            image = Image.open(row["path"]).convert("RGB")

            # Prepare model input
            image_tensor = validation_transform(image).unsqueeze(0)
            image_tensor = image_tensor.to(device)

            # Prepare RGB image for visualization
            resized_image = resize(image)

            image_rgb = (
                np.array(resized_image).astype(np.float32) / 255.0
            )

            # Select predicted class
            target_class = label_encoder[row["folder"]]

            targets = [ClassifierOutputTarget(target_class)]

            # Generate Grad-CAM
            grayscale_cam = cam(
                input_tensor=image_tensor,
                targets=targets
            )[0]

            cam_image = show_cam_on_image(
                image_rgb,
                grayscale_cam,
                use_rgb=True
            )

            # Create side-by-side figure
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))

            axes[0].imshow(image_rgb)
            axes[0].set_title("Original image")

            axes[1].imshow(cam_image)
            axes[1].set_title(
                f"A {row['classification_status']} from class {row['folder']} (actual class ({row['label']}))"
            )

            for ax in axes:
                ax.axis("off")

            fig.tight_layout()

            # Save figure into memory as PNG
            buffer = io.BytesIO()

            fig.savefig(
                buffer,
                format="png",
                dpi=150,
                bbox_inches="tight"
            )

            plt.close(fig)

            buffer.seek(0)
            output_image = Image.open(buffer).convert("RGB").copy()
            buffer.close()

            # Preserve your original folder structure
            filename = Path(row["path"]).stem + ".png"

            path = (
                f"{row['folder']}/"
                f"{row['classification_status']}/"
                f"{filename}"
            )

            yield {path: output_image}

def confusion_bar_plot(predictions, dataset):
    fig, ax =plt.subplots(figsize=(10,5))
    dataset='train'
    ax.set_title(f'Confusion {dataset} set')
    predictions.groupby('label')['prediction'].value_counts().unstack().plot(kind='bar', 
                                                                            color={'vibora': 'blue', 
                                                                                    'coral': 'red', 
                                                                                    'falsa_vibora': 'green', 
                                                                                    'falsa_coral': 'orange'},
                                                                            ax=ax
                                                                            )
    return fig

def classification_report_to_png(predictions, dataset):
    report=classification_report(
                      predictions['label'], 
                      predictions['prediction'], 
                    )

    report=[line for line in report.split('\n') if len(line)!=0]

    report_columns=[' ']+[line for line in report[0].split(' ') if len(line)!=0]

    report_rows=[re.split(r"\s+", line) for line in report[1:] ]

    report_rows=[row[1:] if len(row)!=5 else row for row in report_rows]

    report_rows=[row for row in report_rows if len(row)==5][:-1]



    # Convert report to DataFrame
    report_df = pd.DataFrame(report_rows,columns=report_columns).transpose()

    # Create figure
    fig, ax = plt.subplots(
    figsize=(9, 4 + 0.4 * len(report_df))
    )

    ax.axis("off")

    # Create table
    table = ax.table(
    cellText=report_df.round(3).values,
    rowLabels=report_df.index,
    colLabels=report_df.columns,
    cellLoc="center",
    rowLoc="center",
    loc="center",
    )

    # Formatting
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    ax.set_title(
    f"Classification Report {dataset}",
    fontsize=16,
    fontweight="bold",
    pad=20,
    )

    plt.tight_layout()
    return fig
