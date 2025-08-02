"""Load the Kaggle Hotel Reservations dataset."""
import pandas as pd

TARGET = "booking_status"
CATEGORICAL = ["type_of_meal_plan", "room_type_reserved", "market_segment_type"]


def load_bookings(path):
    """Return booking features and labels, where 1 means canceled."""
    table = pd.read_csv(path)
    missing = {TARGET, *CATEGORICAL} - set(table.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")
    unknown = set(table[TARGET].unique()) - {"Canceled", "Not_Canceled"}
    if unknown:
        raise SystemExit(f"Unexpected booking statuses: {unknown}")
    labels = (table[TARGET] == "Canceled").astype(int)
    # The booking ID identifies a row and says nothing about cancellation.
    features = table.drop(columns=[TARGET, "Booking_ID"], errors="ignore")
    return features, labels
