# Amazon Delivery Analysis
Karissa Hinckley

## Introduction:

This dataset comes from Kaggle and contains over 43,000 Amazon
deliveries. This dataset contains information about the orders, delivery
conditions including weather, traffic, delivery times and information
about the delivery agent as well as information about the delivery items
as well. The goal of this project is to identify patterns and see what
factors are associated with longer delivery times.

Research Question: What factors affect the delivery time of packages?

``` python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
```

``` python
data = pd.read_csv("C:/Users/karis/Downloads/amazon_delivery.csv")

data.head()
data.shape
data.columns
data.describe()
data.info()
```

    <class 'pandas.DataFrame'>
    RangeIndex: 43739 entries, 0 to 43738
    Data columns (total 16 columns):
     #   Column           Non-Null Count  Dtype  
    ---  ------           --------------  -----  
     0   Order_ID         43739 non-null  str    
     1   Agent_Age        43739 non-null  int64  
     2   Agent_Rating     43685 non-null  float64
     3   Store_Latitude   43739 non-null  float64
     4   Store_Longitude  43739 non-null  float64
     5   Drop_Latitude    43739 non-null  float64
     6   Drop_Longitude   43739 non-null  float64
     7   Order_Date       43739 non-null  str    
     8   Order_Time       43739 non-null  str    
     9   Pickup_Time      43739 non-null  str    
     10  Weather          43648 non-null  str    
     11  Traffic          43739 non-null  str    
     12  Vehicle          43739 non-null  str    
     13  Area             43739 non-null  str    
     14  Delivery_Time    43739 non-null  int64  
     15  Category         43739 non-null  str    
    dtypes: float64(5), int64(2), str(9)
    memory usage: 5.3 MB

I began by loading in the data, taking a look at the shape, columns and
basic statistics of each column before beginning my analysis.

``` python
data = data.drop_duplicates()
data.isnull().sum()
data['Weather'].str.lower()
data ['Traffic'].str.lower()
data['Vehicle'].str.lower()
data['Area'].str.lower()
data['Category'].str.lower()
```

    0           clothing
    1        electronics
    2             sports
    3          cosmetics
    4               toys
                ...     
    43734           home
    43735        jewelry
    43736           home
    43737        kitchen
    43738      cosmetics
    Name: Category, Length: 43739, dtype: str

I ensured there were no duplicates in the data. I then checked for nulls
and ensured all the string variables were all lowercase for future use.

``` python
data['Order_Date'] = pd.to_datetime(data['Order_Date'])
data['Order_Date']

data['Day_of_Week'] = data['Order_Date'].dt.day_name()
data['Day_of_Week']

data['Order_Time'] = pd.to_datetime(data['Order_Time'], format = '%H:%M:%S', errors= 'coerce')
data['Order_Time']

data['Pickup_Time'] = pd.to_datetime(data['Pickup_Time'], format = '%H:%M:%S', errors= 'coerce')
data['Pickup_Time']
```

    0       1900-01-01 11:45:00
    1       1900-01-01 19:50:00
    2       1900-01-01 08:45:00
    3       1900-01-01 18:10:00
    4       1900-01-01 13:45:00
                    ...        
    43734   1900-01-01 11:45:00
    43735   1900-01-01 20:10:00
    43736   1900-01-01 00:05:00
    43737   1900-01-01 13:40:00
    43738   1900-01-01 17:15:00
    Name: Pickup_Time, Length: 43739, dtype: datetime64[us]

I converted the order date to datetime because it was previously a
string. I created a new column called Day of the week which indicates
which day of the week the delivery was made. I also converted order time
to datetime since it was a str as well and did the exact same thing to
pick up time. I specified the format to match the format it was already
in of hour, minutes, seconds and set errors equal to coerce to have
invalid formatted rows to put NAT instead of causing an error.

``` python
data['Latitude_difference'] = (data['Store_Latitude'] - data ['Drop_Latitude']).abs()

data['Longitude_difference'] = (data['Store_Longitude'] - data ['Drop_Longitude']).abs()

data['Shipment_Distance'] = data ['Latitude_difference'] + data['Longitude_difference']
```

I calculated the difference in both Latitude and Longitude from the
store location coordinates and the drop off location coordinates and
used absolute values since some coordinates have negative values. I then
made a new column called shipment distance where I took the total
latitude difference plus the total longitude difference.

``` python
data['Delivery_Time'].describe()

data['Delivery_Category'] = ''

data.loc[data['Delivery_Time'] <= 90, 'Delivery_Category'] = 'Short'

data.loc[(data['Delivery_Time'] > 90) & (data['Delivery_Time']<= 160), 'Delivery_Category'] = 'Medium'

data.loc[data['Delivery_Time'] > 160, 'Delivery_Category'] = 'Long'

data['Delivery_Category']

data['Delivery_Category'].value_counts()
```

    Delivery_Category
    Medium    21358
    Short     12297
    Long      10084
    Name: count, dtype: int64

I first looked at the statistics for the delivery time column and
decided to break delivery time into 3 categories (short, medium, long).
I used the lower 25% as short, the middle 50% as medium and the upper
25% as long.

``` python
data['Delivery_Category'].value_counts().plot(kind = 'bar', title = 'Number of Deliveries by Delivery Time Category', xlabel = 'Delivery Category', ylabel='Number of Deliveries')
plt.show()
```

![](readme_files/figure-commonmark/cell-8-output-1.png)

From this visualization we can see the distribution of deliveries into
Short, Medium and Long. As expected medium had the most counts and short
deliveries were the second most popular and long deliveries had about
2,000 less at deliveries compared to short.

``` python
data.columns
data['Vehicle']

vehicle_time = data.groupby('Vehicle')['Delivery_Time'].mean()

vehicle_time.plot(kind = 'bar', title = 'Average Delivery Time by Vehicle Type', xlabel= 'Vehicle Type', ylabel= 'Average Delivery Time')
plt.show()
```

![](readme_files/figure-commonmark/cell-9-output-1.png)

I wanted to make another comparison between delivery times and what
could lead to longer delivery times. I wondered if a certain vehicle
time was associated with high delivery time. I made vehicle time that
grouped the different vehicle types together and then took their mean
delivery time per vehicle group and graphed it in a bar chart for easy
comparison. The visualization does not show much difference in average
delivery time amongst the groups but motorcycles did have the longest
delivery time which was interesting.

``` python
data.columns
data['Traffic']

vehicle_time = data.groupby('Traffic')['Delivery_Time'].mean()

vehicle_time.plot(kind = 'bar', title = 'Average Delivery Time by Traffic Level', xlabel= 'Traffic Level', ylabel= 'Average Delivery Time')
plt.show()
```

![](readme_files/figure-commonmark/cell-10-output-1.png)

I wanted to make another comparison between delivery times and traffic
levels. We can see that “jam” traffic level had the longest delivery
time as expected.

``` python
sns.set_theme()
plt.figure(figsize=(10,6))
sns.scatterplot(data = data,
              x='Delivery_Time',
              y='Shipment_Distance',
              hue='Day_of_Week',
              palette= 'pastel',
              s = 150)
plt.title('Delivery Time vs Shipment Distance by Day of the Week')
plt.legend(title = 'Day of the Week', loc = 'upper right')
plt.xlabel('Delivery Time')
plt.ylabel('Shipment Distance')
plt.show()
```

![](readme_files/figure-commonmark/cell-11-output-1.png)

I wanted to see if there was any correlation between the delivery time
and the shipment’s distance. I set the color to be different for each
day of the week to see if certain days of the week tended to have longer
delivery times. You can see a big spread of delivery time for shipment
distance around zero and again there is a large spread around 25 to 50
miles. Based on the colors of each dot, there is no clear day beyond
Sundays (purple) that tend to have long delivery times.

``` python
data.columns
```

    Index(['Order_ID', 'Agent_Age', 'Agent_Rating', 'Store_Latitude',
           'Store_Longitude', 'Drop_Latitude', 'Drop_Longitude', 'Order_Date',
           'Order_Time', 'Pickup_Time', 'Weather', 'Traffic', 'Vehicle', 'Area',
           'Delivery_Time', 'Category', 'Day_of_Week', 'Latitude_difference',
           'Longitude_difference', 'Shipment_Distance', 'Delivery_Category'],
          dtype='str')

Which traffic connditions have the longest delivery times on average?

``` python
data.groupby('Traffic')['Delivery_Time'].mean().sort_values(ascending=False)
```

    Traffic
    Jam        147.758980
    High       129.424115
    Medium     126.839669
    NaN        120.670330
    Low        101.354557
    Name: Delivery_Time, dtype: float64

Jam traffic conditions have the longest delivery times on average.

Which areas have the longest delivey times on average?

``` python
data.groupby('Area')['Delivery_Time'].mean().sort_values(ascending=False)
```

    Area
    Semi-Urban        238.552632
    Metropolitian     129.702459
    Urban             109.434520
    Other             104.464851
    Name: Delivery_Time, dtype: float64

Semi-urban areas have the longest delivery times on average.

Are the delivery agents rating related to delivery times?

``` python
data.groupby('Agent_Rating')['Delivery_Time'].mean().sort_values(ascending=False)
```

    Agent_Rating
    3.1    182.758621
    2.5    180.300000
    3.3    180.200000
    2.7    179.318182
    3.9    178.284264
    3.2    177.172414
    2.9    175.578947
    3.8    175.328947
    3.4    173.468750
    3.5    173.040161
    3.7    172.773333
    2.6    172.772727
    3.6    171.357488
    2.8    168.842105
    4.2    165.612835
    4.4    165.235856
    4.1    165.173427
    4.3    165.139106
    4.0    163.881151
    3.0    163.333333
    1.0    130.000000
    5.0    120.976727
    4.6    116.644524
    4.7    115.208905
    4.9    114.763670
    6.0    113.981132
    4.8    113.962927
    4.5    112.076294
    Name: Delivery_Time, dtype: float64

It appears that there is some are associated with lower agent ratings
and higher delivery times and higher agent ratings having shorter
delivery times. However there are some variations meaning other factors
influencing agent ratings.

Do certian days of the week have longest delivery times?

``` python
data.groupby('Day_of_Week')['Delivery_Time'].mean().sort_values(ascending= False)
```

    Day_of_Week
    Wednesday    131.671128
    Friday       126.893661
    Saturday     124.985447
    Sunday       124.976690
    Monday       124.785186
    Tuesday      120.252137
    Thursday     119.771691
    Name: Delivery_Time, dtype: float64

Wednesday has he longest delivery times.

Which weather conditions are associated with longest delivery times?

``` python
data.groupby('Weather')['Delivery_Time'].mean().sort_values(ascending= False)
```

    Weather
    Cloudy        138.286773
    Fog           136.570833
    Windy         123.658037
    Sandstorms    123.238509
    Stormy        123.211825
    Sunny         103.664453
    Name: Delivery_Time, dtype: float64

Cloudy weather conditions are associated with longest delivery times on
average which is interesting since I would assume stormy and dangerous
driving conditions like sandstorms would have the longest delivery
times.

``` python
sm.formula.ols(data= data, formula='Delivery_Time ~ Agent_Age + Weather + Traffic + Vehicle + Area + Category + Day_of_Week').fit().summary()
data['Category'].unique()
```

    <StringArray>
    [    'Clothing',  'Electronics',       'Sports',    'Cosmetics',
             'Toys',       'Snacks',        'Shoes',      'Apparel',
          'Jewelry',     'Outdoors',      'Grocery',        'Books',
          'Kitchen',         'Home', 'Pet Supplies',     'Skincare']
    Length: 16, dtype: str

I ran an ordinary least squared regression to see how each of the
regressors affect delivery time. Looking at the results the coefficients
that are significant are all weather conditions, traffic conditions,
vehicle type, area and agent’s age. One thing to note is that there is a
wide variety in coefficients for categories. At first glance grocery
sticks out at negative 106 but one thing to note is that grocery is in
comparison to the first category which would be apparel so that is the
difference between apparel and groceries. Grocery having the shortest
delivery time makes sense since they often contain perishable items. All
days of the week were significant at the 10% level. The r squared is
approximately 0.529 meaning around 52.9% of the variation in delivery
time can be explained by the variables included in the regression.

## Conclusion

Throughout this analysis it shows there are many variables that affect
delivery times. Some limitations of this data is that the dataset is
from Kaggle so the data might be manipulated and there is also a lack of
information on how long the projected delivery time should be for this
shipment. Lastly, shipment distance was calculated using the difference
in longitude and latitude which might not be the most accurate distance.
