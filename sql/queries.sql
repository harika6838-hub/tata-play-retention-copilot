-- Query 1: Total number of subscribers
SELECT COUNT(*) AS total_subscribers
FROM subscribers;


-- Query 2: Churned and active subscribers
SELECT
    churned,
    COUNT(*) AS subscriber_count
FROM subscribers
GROUP BY churned;


-- Query 3: Subscriber count by city
SELECT
    city,
    COUNT(*) AS subscriber_count
FROM subscribers
GROUP BY city
ORDER BY subscriber_count DESC;


-- Query 4: Successful recharge amount by subscriber
SELECT
    subscriber_id,
    SUM(CAST(amount_inr AS REAL)) AS total_recharge
FROM recharges
WHERE LOWER(status) = 'success'
GROUP BY subscriber_id
ORDER BY total_recharge DESC
LIMIT 10;