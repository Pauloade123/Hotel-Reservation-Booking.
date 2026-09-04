# Hotel Reservation Cancellation Prediction

Predicting whether a hotel booking will be cancelled, using guest, booking, and stay
characteristics — with the goal of giving a hotel enough warning to plan around likely
no-shows and cancellations rather than being blindsided by them.

## Why this project

Cancellations are a real operational headache for hotels — a cancelled booking discovered
too late means an empty room that could've been sold or overbooked against. This is a
classic case where a fairly simple classifier, if it flags risk early enough, can directly
save a business money.

## Data

[Kaggle Hotel Reservations dataset](https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset)
— 36,275 bookings with 19 features covering guest counts, stay length, meal plan, room type,
lead time, market segment, guest history, and price.

## Approach

1. Cleaned obvious data issues (e.g. \$0/night rooms treated as a data entry error, not a free stay)
2. Combined separate year/month/day columns into a proper date field
3. Ran feature-by-feature EDA against cancellation status before modeling anything
4. Removed outliers (IQR) on lead time and price
5. Built a class-weighted logistic regression, since cancellations are the minority class (~31%)

## Results

| Metric | Cancelled | Not Cancelled |
|---|---|---|
| Precision | 0.60 | 0.89 |
| Recall | **0.78** | 0.76 |
| F1 | 0.68 | 0.82 |

**76.9% overall accuracy**, but the number that actually matters here is **78% recall on
cancellations** — the model correctly flags about 78 out of every 100 bookings that end up
cancelled, which is what a hotel actually needs to plan around.

## What drives cancellations

- **Lead time** — the strongest single signal. Bookings made 100+ days out cancel far more
  than last-minute (<20 day) bookings
- **Booking channel** — online bookings cancel more than offline ones
- **Guest history** — new guests cancel much more than repeat guests
- **Special requests** — guests with 1+ special requests are less likely to cancel
- **Price** — counter-intuitively, the priciest rooms had the *lowest* cancellation rate,
  likely because they're booked for specific occasions rather than casually

## What I'd do differently next time

- Try a tree-based model (Random Forest / XGBoost) to see if it beats logistic regression's recall
- Engineer a proper seasonality feature from the date field instead of dropping it before modeling
- Threshold-tune instead of using the default 0.5 cutoff, since recall matters more than precision here

## Tech

Python · pandas · scikit-learn (LogisticRegression, class_weight='balanced') ·
category_encoders · seaborn/matplotlib · Streamlit (deployment)

## Notebook

See [`hotel_reservation_prediction.ipynb`](./hotel_reservation_prediction.ipynb) — narrated
section by section.
