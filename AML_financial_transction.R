# Fraud detection in financial transactions

# Models: Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes
# Target: isFraud (1 = Fraud, 0 = Legit)


# to install any missing packages
packages <- c("tidyverse", "caret", "rpart", "rpart.plot",
              "randomForest", "e1071", "pROC", "corrplot")

for (pkg in packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg)
    library(pkg, character.only = TRUE)
  }
}

set.seed(42)   # so results are the same every time run


# 1. loading the data

df <- read.csv("Financial_Transactions.csv", stringsAsFactors = FALSE)

# quick look at the data
cat("Rows:", nrow(df), "| Columns:", ncol(df), "\n")
head(df)
str(df)
summary(df)

# how many fraud vs legit
table(df$isFraud)
prop.table(table(df$isFraud))   # shows percentages


# 2. exploring the data 

# plot 1: class distribution
barplot(table(df$isFraud),
        names.arg = c("Legit (0)", "Fraud (1)"),
        col = c("steelblue", "tomato"),
        main = "How Many Fraud vs Legit Transactions?",
        ylab = "Count")

# plot 2: transaction type vs fraud
type_fraud <- table(df$type, df$isFraud)
barplot(t(type_fraud),
        beside = TRUE,
        col = c("steelblue", "tomato"),
        legend.text = c("Legit", "Fraud"),
        main = "Transaction Type vs Fraud Status",
        las = 2,
        ylab = "Count")

# plot 3: distribution of transaction amount
# using log scale because amounts vary a lot
hist(log1p(df$amount[df$isFraud == 0]),
     col = rgb(0.2, 0.6, 0.2, 0.5),
     main = "Log(Amount) – Legit vs Fraud",
     xlab = "log(Amount + 1)",
     breaks = 40)
hist(log1p(df$amount[df$isFraud == 1]),
     col = rgb(0.8, 0.2, 0.2, 0.5),
     add = TRUE,
     breaks = 40)
legend("topright", legend = c("Legit", "Fraud"),
       fill = c(rgb(0.2, 0.6, 0.2, 0.5), rgb(0.8, 0.2, 0.2, 0.5)))

# five interesting facts
cat("\n--- 5 Interesting Facts ---\n")

# fact 1: fraud occurs only in TRANSFER and CASH_OUT
cat("\nFact 1 - Transaction types that contain fraud:\n")
print(unique(df$type[df$isFraud == 1]))

# fact 2: fraud transactions tend to have higher amounts
cat("\nFact 2 - Median amount (Legit vs Fraud):\n")
tapply(df$amount, df$isFraud, median, na.rm = TRUE)

# fact 3: fraud drains origin account balance to zero
cat("\nFact 3 - Mean balance drop at origin (Fraud vs Legit):\n")
tapply(df$oldbalanceOrg - df$newbalanceOrig, df$isFraud, mean, na.rm = TRUE)

# fact 4: class imbalance (fraud = ~34%, legit = ~66%)
cat("\nFact 4 - Fraud rate:\n")
round(prop.table(table(df$isFraud)) * 100, 1)

# fact 5: some destination balances are negative 
cat("\nFact 5 - Negative destination balances:\n")
sum(df$oldbalanceDest < 0, na.rm = TRUE)

# --- descriptive stats table for key numeric columns ---
cat("\nDescriptive Statistics:\n")
df_num <- df[, c("amount", "oldbalanceOrg", "newbalanceOrig",
                 "oldbalanceDest", "newbalanceDest")]
print(sapply(df_num, function(x) c(
  Min    = min(x, na.rm = TRUE),
  Mean   = mean(x, na.rm = TRUE),
  Median = median(x, na.rm = TRUE),
  Max    = max(x, na.rm = TRUE),
  SD     = sd(x, na.rm = TRUE)
)))


# 3. pre-processing

# 3a. checks missing values ---
cat("\nMissing values per column:\n")
print(colSums(is.na(df)))

# fill missing numeric values with the column median
for (col in names(df)) {
  if (is.numeric(df[[col]]) && any(is.na(df[[col]]))) {
    df[[col]][is.na(df[[col]])] <- median(df[[col]], na.rm = TRUE)
  }
}

cat("After imputation – missing values:\n")
print(colSums(is.na(df)))

# 3b. remove ID columns (because it not useful for prediction) ---
df <- df[ , !(names(df) %in% c("nameOrig", "nameDest"))]

# 3c. encode categorical variables as numbers ---
df$type            <- as.integer(factor(df$type))
df$Amount.Category <- as.integer(factor(df$Amount.Category))

# 3d. boxplot to see outliers ---
par(mfrow = c(1, 3))
boxplot(amount ~ isFraud, data = df, col = c("steelblue","tomato"),
        names = c("Legit","Fraud"), main = "Amount", outline = FALSE)
boxplot(oldbalanceOrg ~ isFraud, data = df, col = c("steelblue","tomato"),
        names = c("Legit","Fraud"), main = "Old Balance (Origin)", outline = FALSE)
boxplot(oldbalanceDest ~ isFraud, data = df, col = c("steelblue","tomato"),
        names = c("Legit","Fraud"), main = "Old Balance (Dest)", outline = FALSE)
par(mfrow = c(1, 1))
# note: we keep outliers because extreme values helps to detect fraud signal

# 3e. correlation matrix ---
corrplot(cor(df), method = "color", type = "lower",
         addCoef.col = "black", number.cex = 0.7,
         tl.col = "black", title = "Correlation Matrix", mar = c(0,0,1,0))

# 3f. quick PCA to see if classes are separable ---
pca_result <- prcomp(df[ , names(df) != "isFraud"], scale. = TRUE)

# scree plot
plot(pca_result, type = "l", main = "PCA Scree Plot")

# PC1 vs PC2 coloured by fraud
plot(pca_result$x[, 1], pca_result$x[, 2],
     col = ifelse(df$isFraud == 1, "tomato", "steelblue"),
     pch = 16, cex = 0.5, alpha = 0.5,
     xlab = "PC1", ylab = "PC2",
     main = "PCA: PC1 vs PC2 (Red=Fraud, Blue=Legit)")

# 3g. convert target to factor (required by caret) ---
df$isFraud <- factor(df$isFraud, levels = c(0, 1),
                     labels = c("Legit", "Fraud"))


# 4. Train/Test Split ─────────────────────────────────

# 70% for training, 30% for testing
# createDataPartition keeps the same fraud ratio in both splits
split_index <- createDataPartition(df$isFraud, p = 0.70, list = FALSE)
train_data  <- df[ split_index, ]
test_data   <- df[-split_index, ]

cat("\nTraining set size:", nrow(train_data))
cat("\nTest set size:", nrow(test_data), "\n")

# Separate features (X) and target (y)
X_train <- train_data[ , names(train_data) != "isFraud"]
y_train <- train_data$isFraud
X_test  <- test_data[ , names(test_data) != "isFraud"]
y_test  <- test_data$isFraud

# Scaled versions (needed for KNN)
X_train_scaled <- as.data.frame(scale(X_train))
X_test_scaled  <- as.data.frame(scale(X_test,
                                      center = attr(scale(X_train), "scaled:center"),
                                      scale  = attr(scale(X_train), "scaled:scale")))


# 5. train 5 Models with 5-Fold Cross-Validation ─────

# we use 5-fold CV inside training to pick the best parameters
cv_control <- trainControl(
  method       = "cv",       # cross-validation
  number       = 5,          # 5 folds
  classProbs   = TRUE,       # needed to get probability scores
  summaryFunction = twoClassSummary
)


# model 1: Logistic Regression 
# Good baseline; works well for linear relationships
cat("\nTraining Logistic Regression...\n")
lr_model <- train(
  isFraud ~ .,
  data      = train_data,
  method    = "glm",
  family    = "binomial",
  metric    = "ROC",
  trControl = cv_control
)

# model 2: Decision Tree 
# Easy to visualise and interpret; can overfit if too deep
cat("Training Decision Tree...\n")
dt_model <- train(
  isFraud ~ .,
  data       = train_data,
  method     = "rpart",
  metric     = "ROC",
  trControl  = cv_control,
  tuneLength = 5            # tries 5 values of complexity parameter cp
)

# plots the tree to show the rules it learned 
rpart.plot(dt_model$finalModel,
           main = "Decision Tree Structure",
           extra = 104, type = 4)

# model 3: Random Forest 
# builds many trees and averages them
cat("Training Random Forest...\n")
rf_model <- train(
  isFraud ~ .,
  data       = train_data,
  method     = "rf",
  metric     = "ROC",
  trControl  = cv_control,
  tuneLength = 3,           # tries 3 values of mtry
  ntree      = 100          # 100 trees 
)

# model 4: KNN (K-Nearest Neighbors)predicts based on closest training examples
cat("Training KNN...\n")
knn_model <- train(
  x         = X_train_scaled,
  y         = y_train,
  method    = "knn",
  metric    = "ROC",
  trControl = cv_control,
  tuneGrid  = data.frame(k = c(3, 5, 7, 9))   # try 4 values of k
)
cat("Best k chosen by CV:", knn_model$bestTune$k, "\n")

# model 5: Naive Bayes
# simple probabilistic model; assumes features are independent
cat("Training Naive Bayes...\n")
nb_model <- train(
  isFraud ~ .,
  data      = train_data,
  method    = "naive_bayes",
  metric    = "ROC",
  trControl = cv_control
)


# 6. makes predictions on test set

lr_pred   <- predict(lr_model,  X_test)
lr_prob   <- predict(lr_model,  X_test,  type = "prob")[, "Fraud"]

dt_pred   <- predict(dt_model,  X_test)
dt_prob   <- predict(dt_model,  X_test,  type = "prob")[, "Fraud"]

rf_pred   <- predict(rf_model,  X_test)
rf_prob   <- predict(rf_model,  X_test,  type = "prob")[, "Fraud"]

knn_pred  <- predict(knn_model, X_test_scaled)
knn_prob  <- predict(knn_model, X_test_scaled, type = "prob")[, "Fraud"]

nb_pred   <- predict(nb_model,  X_test)
nb_prob   <- predict(nb_model,  X_test,  type = "prob")[, "Fraud"]


# 7. evaluate each model

# helper function to get all metrics in one go
get_metrics <- function(actual, predicted, probs) {
  cm   <- confusionMatrix(predicted, actual, positive = "Fraud")
  auc  <- auc(roc(as.numeric(actual == "Fraud"), probs, quiet = TRUE))
  return(list(
    Accuracy  = round(cm$overall["Accuracy"], 4),
    Precision = round(cm$byClass["Precision"], 4),
    Recall    = round(cm$byClass["Recall"], 4),
    F1        = round(cm$byClass["F1"], 4),
    AUC       = round(as.numeric(auc), 4)
  ))
}

lr_metrics  <- get_metrics(y_test, lr_pred,  lr_prob)
dt_metrics  <- get_metrics(y_test, dt_pred,  dt_prob)
rf_metrics  <- get_metrics(y_test, rf_pred,  rf_prob)
knn_metrics <- get_metrics(y_test, knn_pred, knn_prob)
nb_metrics  <- get_metrics(y_test, nb_pred,  nb_prob)

# prints the confusion matrices
cat("\n=== Confusion Matrices ===\n")
cat("\nLogistic Regression:\n")
print(confusionMatrix(lr_pred, y_test, positive = "Fraud")$table)
cat("\nDecision Tree:\n")
print(confusionMatrix(dt_pred, y_test, positive = "Fraud")$table)
cat("\nRandom Forest:\n")
print(confusionMatrix(rf_pred, y_test, positive = "Fraud")$table)
cat("\nKNN:\n")
print(confusionMatrix(knn_pred, y_test, positive = "Fraud")$table)
cat("\nNaive Bayes:\n")
print(confusionMatrix(nb_pred, y_test, positive = "Fraud")$table)


# 8. combined results table

results_table <- data.frame(
  Model     = c("Logistic Regression", "Decision Tree",
                "Random Forest", "KNN", "Naive Bayes"),
  Accuracy  = c(lr_metrics$Accuracy,  dt_metrics$Accuracy,
                rf_metrics$Accuracy,  knn_metrics$Accuracy,  nb_metrics$Accuracy),
  Precision = c(lr_metrics$Precision, dt_metrics$Precision,
                rf_metrics$Precision, knn_metrics$Precision, nb_metrics$Precision),
  Recall    = c(lr_metrics$Recall,    dt_metrics$Recall,
                rf_metrics$Recall,    knn_metrics$Recall,    nb_metrics$Recall),
  F1_Score  = c(lr_metrics$F1,        dt_metrics$F1,
                rf_metrics$F1,        knn_metrics$F1,        nb_metrics$F1),
  AUC       = c(lr_metrics$AUC,       dt_metrics$AUC,
                rf_metrics$AUC,       knn_metrics$AUC,       nb_metrics$AUC)
)

cat("\n=== MODEL PERFORMANCE TABLE ===\n")
print(results_table, row.names = FALSE)

# shows the best model
best <- results_table$Model[which.max(results_table$AUC)]
cat("\nBest model:", best, "\n")


# ── STEP 9: Plots ────────────────────────────────────────────

# roc curves for all models
roc_lr  <- roc(as.numeric(y_test == "Fraud"), lr_prob,  quiet = TRUE)
roc_dt  <- roc(as.numeric(y_test == "Fraud"), dt_prob,  quiet = TRUE)
roc_rf  <- roc(as.numeric(y_test == "Fraud"), rf_prob,  quiet = TRUE)
roc_knn <- roc(as.numeric(y_test == "Fraud"), knn_prob, quiet = TRUE)
roc_nb  <- roc(as.numeric(y_test == "Fraud"), nb_prob,  quiet = TRUE)

plot(roc_lr,  col = "#2196F3", lwd = 2,
     main = "ROC Curves – All Five Models")
plot(roc_dt,  col = "#4CAF50", lwd = 2, add = TRUE)
plot(roc_rf,  col = "#FF5722", lwd = 2, add = TRUE)
plot(roc_knn, col = "#9C27B0", lwd = 2, add = TRUE)
plot(roc_nb,  col = "#FF9800", lwd = 2, add = TRUE)
abline(a = 0, b = 1, lty = 2, col = "grey")

legend("bottomright",
       legend = paste(results_table$Model,
                      "– AUC:", results_table$AUC),
       col    = c("#2196F3","#4CAF50","#FF5722","#9C27B0","#FF9800"),
       lwd    = 2, cex = 0.85)

# bar chart of all models side by side
metrics_df <- reshape2::melt(results_table, id.vars = "Model",
                             variable.name = "Metric",
                             value.name    = "Score")

ggplot(metrics_df, aes(Metric, Score, fill = Model)) +
  geom_col(position = "dodge", width = 0.65) +
  scale_fill_manual(values = c("#2196F3","#4CAF50","#FF5722","#9C27B0","#FF9800")) +
  scale_y_continuous(labels = scales::percent, limits = c(0, 1.1)) +
  labs(title = "Model Performance Comparison",
       x = NULL, y = "Score", fill = NULL) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "bottom")

# feature importance of random forest
rf_importance <- varImp(rf_model)
plot(rf_importance, main = "Random Forest – Feature Importance")


cat("\n===========================================\n")
cat("         ANALYSIS COMPLETE!\n")
cat("===========================================\n")
cat("Best model:  ", best, "\n")
cat("Best AUC:    ", max(results_table$AUC), "\n")
cat("===========================================\n")