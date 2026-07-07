import kagglehub

# Download latest version
path = kagglehub.dataset_download("vinayakshanawad/weedcrop-image-dataset")

print("Path to dataset files:", path)