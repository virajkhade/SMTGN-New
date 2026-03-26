import cdsapi

print("Connecting to Copernicus weather server...")

# Create API client
client = cdsapi.Client()

# ERA5 dataset name
dataset = "reanalysis-era5-single-levels"

# Request configuration
request = {
    "product_type": "reanalysis",

    # Variables needed for rainfall prediction physics
    "variable": [
        "2m_temperature",          # temperature
        "surface_pressure",        # pressure
        "10m_u_component_of_wind", # wind east-west
        "10m_v_component_of_wind", # wind north-south
        "total_precipitation"      # rainfall (TARGET VARIABLE)
    ],

    # Flood season months (South India Northeast Monsoon)
    "year": [
        "2013","2014","2015","2016","2017",
        "2018","2019","2020","2021","2022"
    ],

    "month": ["10","11","12"],

    # All days
    "day": [
        "01","02","03","04","05","06","07","08","09","10",
        "11","12","13","14","15","16","17","18","19","20",
        "21","22","23","24","25","26","27","28","29","30","31"
    ],

    # 4 observations per day
    "time": ["00:00","06:00","12:00","18:00"],

    # South India region (VERY IMPORTANT for your research paper)
    # [North, West, South, East]
    "area": [16, 72, 8, 86],  # Tamil Nadu + Kerala + Andhra coast + Karnataka coast

    "format": "grib"
}

# Download
client.retrieve(dataset, request, "india_weather.grib")

print("Weather data downloaded successfully 🎉")