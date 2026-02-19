# Object Image Motion Classifier

This project automatically classifies object images into **Moving** and **Static** categories using **Deep Learning feature similarity**.

It uses a pre-trained **ResNet50 CNN model** to extract image embeddings and compares them with reference images using **cosine similarity**.

---

## 📌 Features

* Uses pre-trained **ResNet50 (ImageNet)** for feature extraction
* Compares images using cosine similarity
* Automatically separates images into:

  * 📁 Moving
  * 📁 Static
* Works on a folder of images (batch processing)
* No model training required

---

## 🧠 How It Works

1. Load reference images:

   * `moving.jpg` → example of moving object
   * `static.jpg` → example of static object

2. Extract feature embeddings using ResNet50.

3. For each image in the dataset:

   * Compute similarity with moving reference
   * Compute similarity with static reference
   * Assign label based on higher similarity

4. Copy image to corresponding output folder.

---

## 📂 Project Structure

```
project-folder/
│
├── Rabbits/            # Input images
├── Moving/             # Output (moving object)
├── Static/             # Output (static object)
│
├── moving.jpg          # Moving reference image
├── static.jpg          # Static reference image
│
├── classify.py         # Main script
└── README.md
```

---

## ⚙️ Requirements

Install dependencies before running:

```bash
pip install torch torchvision opencv-python numpy
```

---

## ▶️ How To Run

1. Place your object images inside the `objects` folder.
2. Add reference images:

   * `moving.jpg`
   * `static.jpg`
3. Run the script:

```bash
python classify.py
```

---

## ✅ Output

After execution:

* Moving objects → `Moving/`
* Static objects → `Static/`

Console output example:

```
object1.jpg → MOVING
object2.jpg → STATIC
✔ Separation Complete!
```

---

## 📊 Model Used

* Pretrained ResNet50
* ImageNet weights
* Feature vector comparison (not classification layer)

---

## 💡 Use Cases

* Animal behavior analysis
* Wildlife monitoring
* Dataset labeling automation
* Computer vision experimentation

---

## 🚀 Future Improvements

* Use video frames instead of images
* Motion detection using optical flow
* Train custom classifier
* Add GUI interface
* Confidence threshold filtering

---

## 👨‍💻 Author

Sourav Kumar Jha

---

## 📜 License

This project is open-source and free to use.
