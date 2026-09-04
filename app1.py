from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

# Initialize FastAPI and load your model once
app = FastAPI(
    title='Hotel Cancellation predictor API', 
    description=(
        'API for predicting whether a hotel reservation will be cancelled'
    ),
    version=1.0,
)

model = joblib.load('model.pkl')

# Define input schema matching hotel dataset features. 

class ReservationInput(BaseModel):
    no_of_adults: int
    no_of_children: int
    no_of_weekend_nights: int
    no_of_week_nights: int
    type_of_meal_plan: int
    required_car_parking_space: str
    room_type_reserved: int
    lead_time: int
    market_segment_type: int
    repeated_guest: str
    no_of_previous_cancellations: int
    no_of_previous_bookings_not_canceled: int
    avg_price_room: int
    no_of_special_requests: int

