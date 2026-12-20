"""Generate a clean 1,000-row sales dataset for the CoginAI 60-second demo."""
import random
from datetime import datetime, timedelta

import pandas as pd

random.seed(42)

categories = ["Electronics", "Office", "Home", "Accessories", "Software"]
regions = ["North", "South", "East", "West"]
channels = ["Online", "Retail", "Wholesale"]

start = datetime(2026, 1, 1)
rows = []
for i in range(1000):
    category = random.choice(categories)
    quantity = random.randint(1, 12)
    base_price = {
        "Electronics": 320,
        "Office": 75,
        "Home": 145,
        "Accessories": 45,
        "Software": 210,
    }[category]
    unit_price = round(base_price * random.uniform(0.85, 1.25), 2)
    revenue = round(quantity * unit_price, 2)
    rows.append({
        "order_id": 1001 + i,
        "order_date": (start + timedelta(days=random.randint(0, 364))).strftime("%Y-%m-%d"),
        "region": random.choice(regions),
        "sales_channel": random.choice(channels),
        "product_category": category,
        "units_sold": quantity,
        "unit_price": unit_price,
        "total_revenue": revenue,
        "customer_rating": round(random.uniform(3.2, 5.0), 1),
    })

pd.DataFrame(rows).to_csv("demo_sales_1000.csv", index=False)
print("Created demo_sales_1000.csv with 1000 rows")
