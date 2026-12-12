# Predictive Modeling for Student Performance

I have completed an assignment on predicting student performance using machine learning. The whole project was done in Google Colab using Python. I used a notebook to train models that predict whether a student passes or fails and to find out which factors are most important.

# About the data

The dataset has 300 students. Since I did not have a file, I created the data directly inside the notebook. This means the script runs without any need to upload files. The columns in the dataset are:

* gender

* study_hours

* attendance

* previous_score

* sleep_hours

* assignments_done

* final_grade

* result (target: 1 if the final grade is 60 or more, 0)

There are 168 students who pass and 132 who fail. If you want to use your data, just replace the data creation cell with `pd.read_csv("your_file.csv")`.

## What I did

* I checked how balanced the pass/fail classes were and looked at the correlation of each feature with the grade.

* I split the data into 75 percent training and 25 percent testing sets. I made sure both sets had the proportion of pass and fail students.

* I trained three models: a regression, a decision tree with a depth limit of 3 and a full decision tree.

* I evaluated each model using accuracy, precision, recall and F1 score on the test set. I also used 5fold cross-validation to get a more reliable F1 score.

* I compared feature importance in three ways: the coefficients from regression, the importance values from the decision tree and permutation importance based on F1 drop.

* I plotted confusion matrices, importance charts and the decision tree structure.

## What I found

Logistic regression performed the best across all evaluation metrics. The full decision tree had accuracy on the training data—1.0—but only 0.773 on the test data, which shows it was overfitting. The depth 3 decision tree had precision but missed about one third of the passing students.

Study hours and previous score were the important features in all three importance methods. Assignments done came next. Attendance and sleep hours had importance once the other features were considered. The decision tree did not use attendance. Sleep hours at all.

In the decision tree, study hours and previous score had similar importance—0.436 and 0.446—so the order between them is not fixed.

Students who study little and do assignments are the ones who need support the most. The feature importance shows association, not cause.

Given the sample size of 300 students and a test set with only 75 students, the results should be seen as tentative. Since the data is synthetic and the passing threshold of 60 is my choice, real student data should be used before making any conclusions.

## Model results

Test set of 75 students.

| Model | Train accuracy | Accuracy | Precision | Recall | F1 score | 5fold CV F1 |

|-------|----------------|----------|-----------|--------|----------|--------------|

| Logistic regression | 0.858 | 0.867 | 0.900 | 0.857 | 0.878 | 0.891 |

| Decision tree (depth 3) | 0.862 | 0.773 | 0.903 | 0.667 | 0.767 0.799 |

| Decision tree (full) | 1.000 | 0.773 | 0.879 | 0.690 | 0.773 | 0.781 |

Feature importance:

| Feature LogReg coefficient | Tree importance | Permutation (F1 drop) |

|---------|--------------------|-----------------|-----------------------|

| Study hours 1.705 | 0.436 | 0.220 |

| Previous score | 1.558 | 0.446 | 0.157 |

| Assignments done | 0.972 | 0.118 0.093 |

| Attendance | 0.576 | 0.000 | 0.012 |

Sleep hours | 0.288 | 0.000 | -0.009 |

Because the test set's small, a single student can change accuracy by about 1.3 percentage points. The cross-validation score is a stable measure.

## Output screenshots

All the plots below were taken from my Google Colab run.

* Final grade. Correlation heatmap

* Confusion matrices

* Feature importance charts

* Decision tree

## Links

* Google Colab: https://colab.research.google.com/drive/1VXay5LEDhVgupLLXnugYwWsyucgwGMQK

## How to run it

1. Open Google Colab.

2. Go to File → Upload notebook. Pick `Predictive_Modeling_Student_Performance.ipynb`.

3. Click Runtime → Run all.

## Files

* `PredictiveModelingStudentPerformanceGoogleColab.ipynb` – the notebook with code and plots

* `student_performance_model.csv` – the dataset

* Screenshots of the plots from Colab

## Libraries

pandas, numpy, matplotlib, seaborn, scikit-learn

## Author

Utkarsh Sawarn
