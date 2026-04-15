import re
import yaml
import json
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

matplotlib.use("Agg")


def convert_price_to_usd(price_string: str) -> float:
    price_text = str(price_string).strip()
    is_european_currency = bool(re.search(r"EUR|€", price_text, re.I))

    dollar_cent_pattern = re.search(r"(\d+)[€$](\d+)¢", price_text)
    if dollar_cent_pattern:
        dollar_part, cent_part = dollar_cent_pattern.groups()
        amount = int(dollar_part) + int(cent_part) / 100
        currency_symbol = re.search(r"[€$]", price_text).group()
        if currency_symbol == "€":
            return round(amount * 1.2, 2)
        return round(amount, 2)

    alt_cent_pattern = re.search(r"[€$]\s*(\d+)[¢](\d+)", price_text)
    if alt_cent_pattern:
        dollar_part, cent_part = alt_cent_pattern.groups()
        amount = int(dollar_part) + int(cent_part) / 100
        currency_symbol = re.search(r"[€$]", price_text).group()
        if currency_symbol == "€":
            return round(amount * 1.2, 2)
        return round(amount, 2)

    cleaned_text = re.sub(r"[€$£¢]|USD|EUR|usd|eur", "", price_text).strip().rstrip(".")
    try:
        amount = float(cleaned_text)
    except ValueError:
        return np.nan

    return round(amount * 1.2, 2) if is_european_currency else round(amount, 2)

TIMESTAMP_FORMATS = [
    "%m/%d/%y %I:%M:%S %p",
    "%H:%M:%S %d-%b-%Y",
    "%H:%M:%S,%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%I:%M:%S %p,%d-%B-%Y",
    "%H:%M:%S, %Y-%m-%d",
    "%H:%M:%S %m/%d/%y",
    "%d-%b-%Y, %H:%M",
    "%I:%M:%S %p %d-%B-%Y",
    "%d-%b-%Y,%I:%M:%S %p",
    "%H:%M:%S,%m/%d/%y",
    "%H:%M, %m/%d/%y",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%m/%d/%y %I:%M:%S %p",
    "%I:%M:%S %p %d-%B-%Y",
    "%d-%B-%Y, %H:%M:%S %p",
    "%d-%b-%Y,%I:%M:%S %p",
    "%d-%B-%Y,%H:%M:%S",
    "%m/%d/%y %H:%M:%S",
    "%H:%M:%S.%f%Y-%m-%d",
]


def parse_timestamp_value(timestamp_string: str) -> pd.Timestamp:
    text = str(timestamp_string).strip()
    text = re.sub(r"\s+", " ", text)
    text = text.replace(",", " ").replace(";", " ")
    text = text.replace("A.M.", "AM").replace("P.M.", "PM")
    text = text.replace("pm", "PM").replace("am", "AM")
    text = re.sub(r"\s+", " ", text).strip()

    try:
        return pd.to_datetime(text, dayfirst=False)
    except Exception:
        pass

    for date_format in TIMESTAMP_FORMATS:
        try:
            return pd.to_datetime(text, format=date_format)
        except Exception:
            continue

    try:
        return pd.to_datetime(text, dayfirst=True)
    except Exception:
        return pd.NaT

class UserGroupFinder:
    def __init__(self, total_users):
        self.parent = list(range(total_users))

    def find_group(self, user_index):
        if self.parent[user_index] != user_index:
            self.parent[user_index] = self.find_group(self.parent[user_index])
        return self.parent[user_index]

    def connect_users(self, user_a, user_b):
        group_a = self.find_group(user_a)
        group_b = self.find_group(user_b)
        self.parent[group_a] = group_b


def identify_real_users(users_data: pd.DataFrame) -> pd.Series:
    finder = UserGroupFinder(len(users_data))
    
    for contact_field in ("email", "phone"):
        for _, grouped_rows in users_data.groupby(contact_field):
            user_indices = grouped_rows.index.tolist()
            for i in range(1, len(user_indices)):
                finder.connect_users(user_indices[0], user_indices[i])

    group_mapping = pd.Series(
        [finder.find_group(i) for i in users_data.index],
        index=users_data.index
    )
    return group_mapping


def load_books_from_yaml(file_path: str) -> pd.DataFrame:
    with open(file_path) as f:
        raw_data = yaml.safe_load(f)
    records = [{key.lstrip(":"): value for key, value in record.items()} for record in raw_data]
    return pd.DataFrame(records)


def canonicalize_author_set(author_value: str) -> str:
    author_parts = [part.strip() for part in str(author_value).split(",") if part and part.strip()]
    unique_parts = sorted(set(author_parts), key=str.lower)
    return ", ".join(unique_parts)


def analyze_bookstore_data(data_directory: str, dataset_label: str) -> dict:
    print(f"\n{'='*60}")
    print(f"  {dataset_label}")
    print(f"{'='*60}")

    raw_users = pd.read_csv(f"{data_directory}/users.csv")
    raw_orders = pd.read_parquet(f"{data_directory}/orders.parquet")
    books_data = load_books_from_yaml(f"{data_directory}/books.yaml")

    users = raw_users.copy()
    users["name"] = users["name"].str.strip()
    users["email"] = users["email"].str.strip().str.lower()
    users["phone"] = users["phone"].str.strip()
    users["phone_normalized"] = users["phone"].str.replace(r"\D", "", regex=True)
    users["address"] = users["address"].fillna("")
    users = users.drop_duplicates()

    orders = raw_orders.copy()
    orders = orders.drop_duplicates()

    orders["price_in_usd"] = orders["unit_price"].apply(convert_price_to_usd)
    
    bad_prices = orders["price_in_usd"].isna()
    if bad_prices.sum():
        print(f"  Dropping {bad_prices.sum()} orders with unparseable price")
        orders = orders[~bad_prices]

    orders["total_paid"] = (orders["quantity"] * orders["price_in_usd"]).round(2)

    orders["transaction_time"] = orders["timestamp"].apply(parse_timestamp_value)
    orders["transaction_time"] = pd.to_datetime(orders["transaction_time"], errors="coerce")
    
    bad_timestamps = orders["transaction_time"].isna()
    if bad_timestamps.sum():
        print(f"  Dropping {bad_timestamps.sum()} orders with unparseable timestamp")
        orders = orders[~bad_timestamps]

    orders["transaction_date"] = orders["transaction_time"].dt.date
    orders["year"] = orders["transaction_time"].dt.year
    orders["month"] = orders["transaction_time"].dt.month
    orders["day"] = orders["transaction_time"].dt.day

    books_data["id"] = pd.to_numeric(books_data["id"], errors="coerce")
    books_data = books_data.dropna(subset=["id"])
    books_data["id"] = books_data["id"].astype(int)
    books_data["author"] = books_data["author"].str.strip()
    books_data["author_set"] = books_data["author"].apply(canonicalize_author_set)

    print(f"  users: {len(users)}, orders: {len(orders)}, books: {len(books_data)}")

    daily_revenue_summary = orders.groupby("transaction_date")["total_paid"].sum().reset_index()
    daily_revenue_summary.columns = ["date", "revenue"]
    daily_revenue_summary = daily_revenue_summary.sort_values("revenue", ascending=False)
    top_5_days = daily_revenue_summary.head(5).copy()
    top_5_days["date_str"] = top_5_days["date"].astype(str)

    print("\nTop 5 Days by Revenue:")
    for _, day_row in top_5_days.iterrows():
        print(f"  {day_row['date_str']}  ${day_row['revenue']:,.2f}")

    users_reindexed = users.reset_index(drop=True)
    users_for_matching = users_reindexed.copy()
    users_for_matching["phone"] = users_for_matching["phone_normalized"]

    user_groups = identify_real_users(users_for_matching)
    unique_real_users = user_groups.nunique()
    print(f"\nUnique Real Users: {unique_real_users}")

    unique_author_combinations = books_data["author_set"].dropna().unique()
    num_unique_author_sets = len(unique_author_combinations)
    print(f"Unique Author Sets: {num_unique_author_sets}")

    orders_with_books = orders.merge(
        books_data[["id", "author_set"]], 
        left_on="book_id", 
        right_on="id", 
        how="left"
    )
    author_sales = orders_with_books.groupby("author_set")["quantity"].sum().sort_values(ascending=False)
    most_popular_author = author_sales.index[0]
    popular_author_copies = author_sales.iloc[0]
    print(f"Most Popular Author: '{most_popular_author}' ({popular_author_copies} copies)")

    user_id_to_group = dict(zip(users_reindexed["id"], user_groups.values))
    orders["user_group"] = orders["user_id"].map(user_id_to_group)
    
    customer_spending = orders.groupby("user_group")["total_paid"].sum()
    top_customer_group = customer_spending.idxmax()
    top_customer_total_spent = customer_spending.max()

    top_customer_user_ids = users_reindexed[user_groups.values == top_customer_group]["id"].tolist()
    print(f"\nTop Customer Group (${top_customer_total_spent:,.2f}):")
    print(f"  user_ids: {sorted(top_customer_user_ids)}")
    print(f"  names: {users_reindexed[user_groups.values == top_customer_group]['name'].tolist()}")

    daily_sorted = daily_revenue_summary.sort_values("date")
    daily_sorted["date_datetime"] = pd.to_datetime(daily_sorted["date"])

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily_sorted["date_datetime"], daily_sorted["revenue"],
            color="#4f86c6", linewidth=1.5, alpha=0.9)
    ax.fill_between(daily_sorted["date_datetime"], daily_sorted["revenue"],
                    alpha=0.15, color="#4f86c6")
    ax.set_title(f"{dataset_label} – Daily Revenue", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=10)
    ax.set_ylabel("Revenue (USD)", fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.xticks(rotation=35, ha="right")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    chart_filename = f"chart_{dataset_label.replace(' ','_')}.png"
    fig.savefig(chart_filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Chart saved -> {chart_filename}")

    return {
        "label": dataset_label,
        "top5_days": top_5_days[["date_str", "revenue"]].values.tolist(),
        "unique_users": unique_real_users,
        "unique_author_sets": num_unique_author_sets,
        "top_author": most_popular_author,
        "top_author_copies": int(popular_author_copies),
        "top_buyer_ids": sorted(top_customer_user_ids),
        "top_buyer_names": users_reindexed[user_groups.values == top_customer_group]["name"].tolist(),
        "top_buyer_spend": round(top_customer_total_spent, 2),
        "daily_revenue": daily_sorted[["date", "revenue"]].assign(
            date=daily_sorted["date"].astype(str)
        )[["date", "revenue"]].values.tolist(),
        "chart_path": chart_filename,
    }


if __name__ == "__main__":
    all_results = {}
    for dataset in ["DATA1", "DATA2", "DATA3"]:
        all_results[dataset] = analyze_bookstore_data(f"{dataset}", dataset)

    def make_json_serializable(value):
        if isinstance(value, (np.int64, np.int32)):
            return int(value)
        if isinstance(value, (np.float64, np.float32)):
            return float(value)
        return value

    with open("results.json", "w") as output_file:
        json.dump(all_results, output_file, default=make_json_serializable, indent=2)
    print("\n\nResults saved to results.json")
