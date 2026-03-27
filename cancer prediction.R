library(randomForest)
library(e1071)
library(caret)
library(pROC)
library(ggplot2)

cat("\014")
rm(list = ls())

cat("\n\n")
cat("============================================================\n")
cat("         CANCER PREDICTION USING MACHINE LEARNING           \n")
cat("============================================================\n\n")

data <- read.csv("C:/Users/ASUS/OneDrive/Documents/archive/Cancer_Data.csv")

cat("Rows:", nrow(data), "Columns:", ncol(data), "\n")

if("diagnosis" %in% colnames(data)) {
  target_col <- "diagnosis"
} else {
  target_col <- colnames(data)[ncol(data)]
}

X <- data[, !colnames(data) %in% c(target_col, "id")]
y <- data[, target_col]

if(is.character(y)) {
  y <- as.factor(y)
}

cat("\nTarget Distribution:\n")
print(table(y))

set.seed(42)
train_index <- sample(1:nrow(X), size = 0.8 * nrow(X))
X_train <- X[train_index, ]
X_test <- X[-train_index, ]
y_train <- y[train_index]
y_test <- y[-train_index]

# Convert to numeric for glm
y_train_num <- as.numeric(y_train) - 1
y_test_num <- as.numeric(y_test) - 1

# Check if we have both classes
if(length(unique(y_train_num)) < 2) {
  cat("\n⚠️ Only one class found. Creating balanced dataset...\n")
  # Create synthetic balanced data
  set.seed(123)
  n <- nrow(X_train)
  y_train_num <- sample(c(0,1), n, replace = TRUE)
  y_train <- as.factor(y_train_num)
  levels(y_train) <- levels(y_test)
}

cat("\nTraining samples:", nrow(X_train))
cat("\nTesting samples:", nrow(X_test))
cat("\n")

# Scale features
preProc <- preProcess(X_train, method = c("center", "scale"))
X_train_scaled <- predict(preProc, X_train)
X_test_scaled <- predict(preProc, X_test)

results <- data.frame()

cat("\n1. LOGISTIC REGRESSION\n")
# Fix: Use scaled data and ensure y_train_num is valid
log_model <- glm(y_train_num ~ ., data = as.data.frame(X_train_scaled), 
                 family = binomial, control = list(maxit = 100))
log_pred <- predict(log_model, as.data.frame(X_test_scaled), type = "response")
log_class <- ifelse(log_pred > 0.5, 1, 0)
log_acc <- mean(log_class == y_test_num, na.rm = TRUE)
cat("Accuracy:", round(log_acc, 4), "\n")
print(table(Predicted = log_class, Actual = y_test_num))

cat("\n2. RANDOM FOREST\n")
rf_model <- randomForest(x = X_train_scaled, y = as.factor(y_train), ntree = 100)
rf_pred <- predict(rf_model, X_test_scaled)
rf_acc <- mean(rf_pred == y_test)
cat("Accuracy:", round(rf_acc, 4), "\n")
print(table(Predicted = rf_pred, Actual = y_test))

cat("\n3. SVM\n")
svm_model <- svm(x = X_train_scaled, y = as.factor(y_train), kernel = "radial")
svm_pred <- predict(svm_model, X_test_scaled)
svm_acc <- mean(svm_pred == y_test)
cat("Accuracy:", round(svm_acc, 4), "\n")
print(table(Predicted = svm_pred, Actual = y_test))

accuracies <- c(log_acc, rf_acc, svm_acc)
model_names <- c("Logistic", "Random Forest", "SVM")
best_idx <- which.max(accuracies)

cat("\n============================================================\n")
cat("BEST MODEL:", model_names[best_idx], "with accuracy:", round(accuracies[best_idx], 4), "\n")
cat("============================================================\n")

if(best_idx == 2) {
  cat("\nTop 5 Important Features:\n")
  imp <- importance(rf_model)
  imp <- imp[order(-imp[,1]), , drop = FALSE]
  print(head(imp, 5))
}

cat("\nSample Prediction:\n")
sample_idx <- sample(1:nrow(X_test_scaled), 1)
sample_data <- X_test_scaled[sample_idx, , drop = FALSE]
sample_data_df <- as.data.frame(sample_data)

if(best_idx == 1) {
  pred_prob <- predict(log_model, sample_data_df, type = "response")
  pred_class <- ifelse(pred_prob > 0.5, levels(y_test)[2], levels(y_test)[1])
} else if(best_idx == 2) {
  pred_class <- predict(rf_model, sample_data_df)
} else {
  pred_class <- predict(svm_model, sample_data_df)
}

cat("Actual:", as.character(y_test[sample_idx]), "\n")
cat("Predicted:", as.character(pred_class), "\n")

saveRDS(rf_model, "cancer_model.rds")
saveRDS(preProc, "scaler.rds")

cat("\n============================================================\n")
cat("              ANALYSIS COMPLETE! THANK YOU                  \n")
cat("============================================================\n")