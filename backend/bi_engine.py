import pandas as pd


def revenue_and_customer_share(df, cluster_col, revenue_col):
    """
    Calculates customer % and revenue % per cluster
    """

    total_customers = len(df)
    total_revenue = df[revenue_col].sum()

    summary = []

    for cluster, group in df.groupby(cluster_col):
        customer_pct = round((len(group) / total_customers) * 100, 2)
        revenue_pct = round((group[revenue_col].sum() / total_revenue) * 100, 2)

        summary.append({
            "cluster": int(cluster),
            "customers_pct": customer_pct,
            "revenue_pct": revenue_pct
        })

    return summary


def generate_marketing_strategy(recency, frequency, monetary):
    """
    Rule-Based Marketing Recommendation Engine
    """

    if monetary > 50000 and frequency < 5:
        return "Loyalty programs, exclusive offers, VIP membership"
    elif monetary < 20000 and frequency > 10:
        return "Discount bundles, cross-selling, referral rewards"
    elif recency > 60:
        return "Re-engagement campaigns, personalized emails"
    else:
        return "Standard promotions and awareness campaigns"
