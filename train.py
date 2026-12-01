import gc
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

gc.collect()
torch.cuda.empty_cache()

# দ্রুতগতির হাইপারপ্যারামিটার (২.৫ - ৩ ঘণ্টায় শেষ হবে)
BATCH_SIZE = 16         # ৮ থেকে বাড়িয়ে ১৬ করা হলো (Mixed Precision থাকায় OOM হবে না)
ACCUMULATION_STEPS = 1  # সরাসরি আপডেট হবে, তাই স্পিড দ্বিগুণ হবে
LEARNING_RATE = 1e-4
EPOCHS = 50             

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

fold_accuracies = []
fold_precisions = []
fold_sensitivities = []
fold_specificities = []

scaler = torch.amp.GradScaler('cuda')

for fold, (train_idx, val_idx) in enumerate(sgkf.split(df, df['label'], groups=df['lesion_id'])):
    print(f"\n========== FOLD {fold+1} / 5 ==========")
    
    train_ds = HAMMultimodalDataset(df.iloc[train_idx], tabular_features[train_idx], transform=train_transform)
    val_ds = HAMMultimodalDataset(df.iloc[val_idx], tabular_features[val_idx], transform=val_transform)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    
    model = MultimodalSkinCancerNet(tab_dim=tabular_features.shape[1], num_classes=7).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for imgs, tabs, labels in train_loader:
            imgs, tabs, labels = imgs.to(device), tabs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = model(imgs, tabs)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
                
            train_loss += loss.item()
            
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {train_loss/len(train_loader):.4f}")
        
    # Validation / Evaluation Loop
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for imgs, tabs, labels in val_loader:
            imgs, tabs = imgs.to(device), tabs.to(device)
            with torch.amp.autocast('cuda'):
                outputs = model(imgs, tabs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(labels.numpy())
            
    acc = accuracy_score(all_targets, all_preds) * 100
    prec = precision_score(all_targets, all_preds, average='macro', zero_division=0) * 100
    sens = recall_score(all_targets, all_preds, average='macro', zero_division=0) * 100
    
    cm = confusion_matrix(all_targets, all_preds)
    FP = cm.sum(axis=0) - np.diag(cm)
    TN = cm.sum() - (FP + (cm.sum(axis=1) - np.diag(cm)) + np.diag(cm))
    spec = np.mean(TN / (TN + FP + 1e-7)) * 100
    
    fold_accuracies.append(acc)
    fold_precisions.append(prec)
    fold_sensitivities.append(sens)
    fold_specificities.append(spec)
    
    res_str = f"Fold {fold+1} Result -> Acc: {acc:.2f}%, Prec: {prec:.2f}%, Sens: {sens:.2f}%, Spec: {spec:.2f}%"
    print(res_str)
    
    # প্রতিটি ফোল্ড শেষে ফলাফল ফাইলে সেভ রাখা (যাতে কোনো কারণে সেশন বন্ধ হলেও ডেটা না হারায়)
    with open("results_backup.txt", "a") as f:
        f.write(res_str + "\n")
    
    del model, optimizer, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()

# চূড়ান্ত গড় ফলাফল
final_summary = (
    "\n=============================================\n"
    f"AVERAGE ACCURACY    : {np.mean(fold_accuracies):.2f}% (Paper: 98.69%)\n"
    f"AVERAGE PRECISION   : {np.mean(fold_precisions):.2f}% (Paper: 77.95%)\n"
    f"AVERAGE SENSITIVITY : {np.mean(fold_sensitivities):.2f}% (Paper: 80.50%)\n"
    f"AVERAGE SPECIFICITY : {np.mean(fold_specificities):.2f}% (Paper: 97.80%)\n"
    "=============================================\n"
)
print(final_summary)
with open("results_backup.txt", "a") as f:
    f.write(final_summary)
