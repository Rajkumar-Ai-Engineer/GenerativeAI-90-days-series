# Day 9 – Machine Learning Algorithms

My beginner notes ✏️ (read top to bottom, then run the notebook!)

## 0. What is Machine Learning?

Normal program: rules + data → answer.\
Machine learning: data + answers → the computer finds the rules.

**Key words**

- **Features (X)** = the inputs (age, size, marks...)
- **Label / Target (y)** = the thing we predict
- **Train** = learn from data | **Test** = check on new data

## 1. Classification vs Regression

|  | Classification | Regression |
| --- | --- | --- |
| Predicts | a **category** | a **number** |
| Examples | Spam / not spam, cat / dog, pass / fail | House price, temperature, salary |
| Algorithms | Logistic Reg, Tree, Forest, KNN | Linear Reg, Tree, Forest, KNN |
| Score | Accuracy | MSE, R² |

Trick: ask "is my answer a label or a number?" Label → classification. Number → regression.

Supervised has answers (y) Unsupervised no answers (clustering)

## 2. Linear Regression

Draws the best straight line through points to predict a number.

y = m·x + c

- **m** = slope (how much y changes when x goes +1)
- **c** = intercept (y when x = 0)

Example: study hours → exam marks. 1 more hour ≈ +5 marks.

Learns by making the **error** (distance from points to line) as small as possible.

👍 simple, fast 👎 only straight-line patterns

## 3. Logistic Regression

Despite the name, it is for classification! It gives a **probability (0 to 1)**.

probability = 1 / (1 + e^-(m·x + c))

This S-shaped curve is the **sigmoid**. If probability ≥ 0.5 → Class 1, else Class 0.

Example: will the student pass? 0.82 → **Pass**.

👍 easy, explains itself 👎 weak on very curvy data

## 4. Decision Tree

A flowchart of yes/no questions.

```
Is petal length < 2.5 ?
   ├─ Yes → Setosa
   └─ No  → Is petal width < 1.8 ?
              ├─ Yes → Versicolor
              └─ No  → Virginica
```

- Picks the question that splits data best (**Gini** or **Entropy** = how mixed a group is)
- Works for both classification and regression

👍 easy to see and explain 👎 overfits if too deep (memorizes). Fix: `max_depth`

## 5. Random Forest

Many trees vote together = wisdom of the crowd 🌳🌳🌳

- Each tree sees a random part of the data and features
- Classification → **majority vote**; Regression → **average**

👍 accurate, less overfitting 👎 slower, harder to read than one tree

## 6. K-Nearest Neighbors (KNN)

"Tell me who your neighbors are, I'll tell you who you are."

1. Pick **K** (say 5)
2. Find the K closest points (distance)
3. They vote → that is the answer

- Small K → noisy Large K → too smooth. Use odd K.
- Always **scale features** first (StandardScaler), distance is sensitive to size!

👍 no training step, simple 👎 slow on big data

## 7. Clustering (K-Means)

No labels. Group similar things together on its own. (Unsupervised)

1. Choose K groups
2. Drop K random centers
3. Assign each point to nearest center
4. Move center to the middle of its group
5. Repeat 3-4 until it stops changing

Example: group shop customers into "budget", "regular", "big spenders".

Pick K with the **elbow method** (plot inertia, choose the bend).

## 8. Quick Cheat Table

| Algorithm | Type | Use when | sklearn class |
| --- | --- | --- | --- |
| Linear Reg | Regression | straight-line trend | `LinearRegression` |
| Logistic Reg | Classification | yes/no, quick baseline | `LogisticRegression` |
| Decision Tree | Both | need to explain rules | `DecisionTreeClassifier` |
| Random Forest | Both | best all-rounder | `RandomForestClassifier` |
| KNN | Both | small data, simple | `KNeighborsClassifier` |
| K-Means | Clustering | no labels, find groups | `KMeans` |

## 9. Practical: Classification with Scikit-learn

Same 7 steps for every model:

```
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)                 # 1 load data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)         # 2 split
model = LogisticRegression(max_iter=200)          # 3 choose model
model.fit(X_train, y_train)                       # 4 train
pred = model.predict(X_test)                      # 5 predict
print(accuracy_score(y_test, pred))               # 6 score
```

Pattern to remember: split → fit → predict → score

## 10. Beginner Mistakes ⚠️

- Testing on the same data you trained on (always split!)
- Forgetting to scale for KNN
- Thinking logistic regression is regression
- Judging only by accuracy when classes are unbalanced
- Very deep tree = overfitting

Next: run day9_ml_notebook.ipynb and change the models! ✅