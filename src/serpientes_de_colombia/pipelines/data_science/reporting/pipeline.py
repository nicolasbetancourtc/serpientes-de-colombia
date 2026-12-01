from kedro.pipeline import Pipeline, node, pipeline
from functools import partial
from .nodes import (
    cf_matrix,
    loss_history_plot,
    get_sample_predictions,
    save_sample_predictions_gradcam,
    confusion_bar_plot,
    classification_report_to_png
)

def create_pipeline(**kwargs):
    return Pipeline(
       
        [  node(  # Log
                func=partial(cf_matrix, dataset="test"),
                inputs=["predictions@pandas", 'label_encoder'],
                outputs="confusion_matrix@matplotlib",
                name="confusion_matrix_node",
            ),
            node(  # Log
                func=partial(cf_matrix, dataset="train"),
                inputs=["predictions_train@pandas", 'label_encoder'],
                outputs="confusion_matrix_train@matplotlib",
                name="confusion_matrix_train_node",
            ),
            
            node(  # Log
                    func=loss_history_plot,
                    inputs="loss_history_fxd_feature@pandas",
                    outputs="loss_history_plot@matplotlib",
                    name=f"loss_history_plot_node",
                ),
            
            node(  # Log
                    func=get_sample_predictions,
                    inputs=["predictions@pandas", "params:sample_size"],
                    outputs="sample_predictions@pandas",
                        name=f"get_sample_predictions_node",
                ),
            node(  # Log
                    func=save_sample_predictions_gradcam,
                    inputs=["sample_predictions@pandas",'model_fxd_feature','params:transforms_params','device','label_encoder'],
                    outputs="sample_predictions_folder",
                        name=f"save_sample_predictions_node",
                ),
            node(  # Log
                func=partial(confusion_bar_plot, dataset="test"),
                inputs=["predictions@pandas"],
                outputs="confusion_bar_plot@matplotlib",
                name="confusion_bar_plot_node",
            ),
            node(  # Log
                func=partial(confusion_bar_plot, dataset="train"),
                inputs=["predictions_train@pandas"],
                outputs="confusion_bar_plot_train@matplotlib",
                name="confusion_bar_plot_train_node",
            ),
            node(  # Log
                func=partial(classification_report_to_png, dataset="test"),
                inputs=["predictions@pandas"],
                outputs="classification_report@matplotlib",
                name="classification_report_node",
            ),
            node(  # Log
                func=partial(classification_report_to_png, dataset="train"),
                inputs=["predictions_train@pandas"],
                outputs="classification_report_train@matplotlib",
                name="classification_report_train_node",
            ),

        
            
        ]
    )