1. Run ```pip install -r requirements.txt```.
2. Save the images in the "images" directory.
3. Run the commanand ```python detector.py images --threshold 0.80``` for results.
4. Threshold Guide:
    1. ```0.80```: Very sensitive, catches images from different angles
    2. ```0.85```: Recommended - catches angle variations, filters false positives
    3. ```0.90```: Catches very similar images
    4. ```0.95```: Only near-identical images
