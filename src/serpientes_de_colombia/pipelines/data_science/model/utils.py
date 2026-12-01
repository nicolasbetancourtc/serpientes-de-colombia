import torch
import time
import pandas as pd
from torchvision import  transforms
from torch.utils.data import DataLoader


def build_transforms(transform_parameters):

    image_size = transform_parameters["image_size"]
    normalization = transform_parameters["normalization"]

    # Common transformations
    train_transforms = [
        transforms.Resize(tuple(image_size))
    ]

    validation_transforms = [
        transforms.Resize(tuple(image_size))
    ]

    # Training augmentations
    train_parameters = transform_parameters["train"]

    if train_parameters["horizontal_flip"]["enabled"]:
        train_transforms.append(
            transforms.RandomHorizontalFlip(
                p=train_parameters["horizontal_flip"]["p"]
            )
        )

    if train_parameters["rotation"]["enabled"]:
        train_transforms.append(
            transforms.RandomRotation(
                degrees=train_parameters["rotation"]["degrees"]
            )
        )

    if train_parameters["color_jitter"]["enabled"]:
        train_transforms.append(
        transforms.RandomApply(
            [
                transforms.ColorJitter(
                    brightness=train_parameters["color_jitter"]["brightness"],
                    contrast=train_parameters["color_jitter"]["contrast"],
                )
            ],
            p=train_parameters["color_jitter"]["p"]
        )
    )

    # Common transformations applied after augmentation
    for transform_list in [
        train_transforms,
        validation_transforms
    ]:
        transform_list.append(transforms.ToTensor())

        transform_list.append(
            transforms.Normalize(
                mean=normalization["mean"],
                std=normalization["std"]
            )
        )

    return (
        transforms.Compose(train_transforms),
        transforms.Compose(validation_transforms)
    )

def load_generators(train_image_dataset,validation_image_dataset, training_params, transform_parameters, label_map, device):

    train_transform,val_transform=build_transforms(transform_parameters)
    
    target_transform=lambda x: label_map.get(x)

    training_set = train_image_dataset.with_transforms(
        transform=train_transform, 
        target_transform=target_transform
        )
    validation_set = validation_image_dataset.with_transforms(
        transform=val_transform, 
        target_transform=target_transform
        )


    training_generator = DataLoader(
        training_set,
        batch_size=training_params['generator_params']["batch_size"],
        #sampler=sampler,
        shuffle=True,
        num_workers=training_params['generator_params'].get("num_workers", 0)
    )
    validation_generator = DataLoader(
        validation_set, 
        shuffle=False,
    **training_params['generator_params']
    )
    device = torch.device("cuda" if device=="cuda" and  torch.cuda.is_available() else "cpu")
    return training_generator, validation_generator


def model_calibration(model, train_dataloader, validation_dataloader, criterion, optimizer, device, num_epochs=10):
    model.to(device)
    loss_history = []
    for epoch in range(num_epochs):

    
        model.eval()
        model.fc.train()
        #model.train()

        train_loss = 0.0
        for idx, (x, y, _) in enumerate(train_dataloader):   # <- ignore path with _
            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            loss = criterion(outputs, y)
            loss_history.append({'loss':loss.item(), 'batch': idx, 'epoch': epoch, 'set': 'train'})


            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            #train_loss += loss.item()

        #train_loss /= len(train_dataloader)

        # ---- Validation ----
        val_loss = 0.0
        model.eval()
        with torch.no_grad():
            correct=0
            total=0
            for idx, (x, y, _) in enumerate(validation_dataloader):  
                x = x.to(device)
                y = y.to(device)

                outputs = model(x)
                loss = criterion(outputs, y)
                loss_history.append({'loss':loss.item(), 'batch': idx, 'epoch': epoch, 'set': 'validation'})
                
                preds = outputs.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

                #val_loss += loss.item()

        #val_loss /= len(validation_dataloader)

        print(f"Epoch {epoch+1}/{num_epochs}")
    return model, pd.DataFrame(loss_history)
                
    
       
   