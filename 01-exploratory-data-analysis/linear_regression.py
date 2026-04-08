import os
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

def get_linear_regression_model(country_code, df, return_model=False):
    # Filter the dataframe for the given country code
    country_df = df[df['code'] == country_code]

    # Extract the relevant columns for average precipitation and average surface temperature
    X = country_df.iloc[:, 2:].values.reshape(-1, 1)  # Assuming temperature data starts from the 3rd column
    y = country_df.iloc[:, 2:].values.flatten()  # Assuming precipitation data is in the same columns

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # Fit a linear regression model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict on the test set
    y_pred = model.predict(X_test)

    # Calculate the mean squared error
    mse = mean_squared_error(y_test, y_pred)

    if return_model:
        return model, X, y
    else:
        return mse
# Read the Excel file
file_path = os.path.join(os.path.dirname(__file__), 'precip.xlsx')
df = pd.read_excel(file_path)

# Get the list of unique country codes
country_codes = df['code'].unique()

# Initialize variables to store the country with the lowest error
lowest_error = float('inf')
lowest_country = None

# Iterate over each country and find the one with the lowest error
for country_code in country_codes:
    mse = get_linear_regression_model(country_code, df)
    if mse < lowest_error:
        lowest_error = mse
        lowest_country = country_code

print(f'The country with the lowest mean squared error is {lowest_country} with an error of {lowest_error}')

# Get the linear regression model for Turkey
country_code = 'TUR'
model, X, y = get_linear_regression_model(country_code, df, return_model=True)

# Plot the data and the regression model
plt.scatter(X, y, color='blue', label='Data points')
plt.plot(X, model.predict(X), color='red', label='Regression line')
plt.xlabel('Average Surface Temperature')
plt.ylabel('Average Precipitation')
plt.title('Linear Regression for Turkey')
plt.legend()
plt.show()