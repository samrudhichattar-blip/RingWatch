import os
import psycopg2


def connect():
    return psycopg2.connect(host=os.getenv("DB_HOST", "localhost"), port=os.getenv("DB_PORT", "5432"),
                            dbname=os.getenv("DB_NAME", "ringwatch"), user=os.getenv("DB_USER", "ringwatch"),
                            password=os.getenv("DB_PASSWORD", "ringwatch"))
