import xgboost as xgb
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV


file_path = "train.csv"
data = pd.read_csv(file_path)

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
print(data.head())

data["Order Date"] = pd.to_datetime(data["Order Date"], format = "%d/%m/%Y")

sales_by_date = data.groupby("Order Date")["Sales"].sum().reset_index()


#Visualizes the sales trend
plt.figure(figsize = (12,6))
plt.plot(sales_by_date["Order Date"], sales_by_date["Sales"], label = "Sales", color = "red")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


def create_lagged_features(data, lag = 1):
    lagged_data = data.copy()
    for i in range(1, lag+1):
        lagged_data[f'lag_{i}'] = lagged_data["Sales"].shift(i)
    return lagged_data

lag = 5

sales_with_lag = create_lagged_features(data[["Order Date", "Sales"]], lag)
sales_with_lag = sales_with_lag.dropna()

#Create a rolling feature for our data, bascially captures the average sales over the past 7 days
sales_with_lag["rolling_mean"] = sales_with_lag["Sales"].shift(1).rolling(7).mean()
sales_with_lag["Rolling_std"] = sales_with_lag["Sales"].shift(1).rolling(7).std()
sales_with_lag["Rolling_mean_30"] = sales_with_lag["Sales"].shift(1).rolling(30).mean()
sales_with_lag["Rolling_std_30"] = sales_with_lag["Sales"].shift(1).rolling(30).std()
sales_with_lag["Rolling_sum"] = sales_with_lag["Sales"].shift(1).rolling(7).sum()



X = sales_with_lag.drop(columns = ["Order Date", "Sales"])
y = sales_with_lag["Sales"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.2, shuffle = False)

model = xgb.XGBRegressor(objective = "reg:squarederror", n_estimators = 100, 
                         learning_rate = 0.1, max_depth = 5)

model.fit(X_train, y_train)

predictions= model.predict(X_test)
rmse_xgb = np.sqrt(mean_squared_error(y_test, predictions))
mae = mean_absolute_error(y_test, predictions)
mae_percentage = mean_absolute_percentage_error(y_test, predictions)



plt.figure(figsize = (12,6))
plt.plot(y_test.index, predictions, label = "Predicted sales", color = "blue")
plt.plot(y_test.index, y_test, label = "Actual sales", color ="red" )
plt.title("Sales Forecasting")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


print("RMSE:", rmse_xgb)
print("MAE:", mae)
print("MAE percentage:", mae_percentage)

#Tune hyperparameters

time_series_cv = TimeSeriesSplit(n_splits = 5)

param_grid = {"n_estimators": [100, 300, 500, 800], "learning_rate": [0.01, 0.1, 0.3, 0.5], 
              "max_depth": [3, 5, 8, 10]}

grid_search = GridSearchCV(estimator = model, param_grid = param_grid, 
                    scoring = "neg_root_mean_squared_error", cv = time_series_cv)

grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_

tuned_model = xgb.XGBRegressor(objective = "reg:squarederror", **best_params)

tuned_model.fit(X_train, y_train)

new_predictions = tuned_model.predict(X_test)

new_RMSE_value = np.sqrt(mean_squared_error(y_test, new_predictions))
new_mae = mean_absolute_error(y_test, new_predictions)
new_mae_percentage = mean_absolute_percentage_error(y_test, new_predictions)


#Create a baseline RSME value
y_pred_base = y_test.shift(1).fillna(method = "bfill")
rmse_base = np.sqrt(mean_squared_error(y_test, y_pred_base))


print("Baseline_RMSE:", rmse_base)
print("new RMSE value:", new_RMSE_value)
print("RMSE:", rmse_xgb)
print("MAE:", new_mae)
print("MAE percentage:", new_mae_percentage)



plt.figure(figsize = (12,6))
plt.plot(y_test.index, new_predictions, label = "New predicted sales", color = "blue")
plt.plot(y_test.index, y_test, label = "Actual sales", color ="red" )
plt.title("Sales Forecasting")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()




                                                    
                                                    