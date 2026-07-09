import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

skl_estimators = [GridSearchCV(SGDClassifier(), {"max_iter": np.linspace(500, 1500, 3, dtype=int),
                                                 "alpha": np.linspace(0.0001, 0.001, 5)}, scoring="f1"),
                  GridSearchCV(SGDClassifier(loss="log_loss"), {"max_iter": np.linspace(500, 1500, 3, dtype=int),
                                                                "alpha": np.linspace(0.0001, 0.001, 5)}, scoring="f1"),
                  GridSearchCV(KNeighborsClassifier(),
                               {"weights": ["uniform", "distance"], "n_neighbors": np.linspace(3, 5, 3, dtype=int)},
                               scoring="f1"),
                  GridSearchCV(DecisionTreeClassifier(), {"max_depth": np.linspace(5, 15, 10, dtype=int)},
                               scoring="roc_auc"),
                  GridSearchCV(RandomForestClassifier(),
                               {"n_estimators": np.linspace(50, 150, 3, dtype=int), "max_depth": [8, 10, 3]},
                               scoring="f1"),
                  GridSearchCV(GradientBoostingClassifier(), {"max_depth": np.linspace(3, 5, 3, dtype=int),
                                                              "n_estimators": np.linspace(50, 150, 3, dtype=int)},
                               scoring="f1")]
