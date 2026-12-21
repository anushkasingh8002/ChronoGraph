"""Entity name aliases and normalisation helpers for ChronoGraph."""

from __future__ import annotations

ALIASES: dict[str, str] = {
    # Cloud providers
    "Google Cloud": "GCP",
    "Google Cloud Platform": "GCP",
    "gcloud": "GCP",
    "gcp": "GCP",
    "Amazon Web Services": "AWS",
    "aws": "AWS",
    # GCP services
    "Google Cloud Storage": "GCS",
    "Google Cloud SQL": "Cloud SQL",
    "Google Kubernetes Engine": "GKE",
    "GKE Autopilot": "GKE",
    "Google BigQuery": "BigQuery",
    "Google Cloud Dataflow": "Dataflow",
    "Google Cloud CDN": "Cloud CDN",
    "Google Cloud DNS": "Cloud DNS",
    "Google Cloud Run": "Cloud Run",
    "Google Cloud Pub/Sub": "Pub/Sub",
    "GCP Pub/Sub": "Pub/Sub",
    "GCP Identity Platform": "Identity Platform",
    # AWS services
    "Amazon RDS": "RDS",
    "AWS RDS": "RDS",
    "Amazon EKS": "EKS",
    "AWS EKS": "EKS",
    "Amazon Redshift": "Redshift",
    "AWS Redshift": "Redshift",
    "Amazon S3": "S3",
    "AWS S3": "S3",
    "Amazon EMR": "EMR",
    "AWS EMR": "EMR",
    "Amazon CloudFront": "CloudFront",
    "AWS CloudFront": "CloudFront",
    "Amazon Cognito": "Cognito",
    "AWS Cognito": "Cognito",
    "Amazon Route 53": "Route53",
    "AWS Route53": "Route53",
    "AWS SQS": "SQS",
    "Amazon SQS": "SQS",
    "AWS ECS": "ECS",
    "Amazon ECS": "ECS",
    "AWS NAT Gateway": "NAT Gateway",
    # Engineers
    "Priya": "Priya Nair",
    "Arjun": "Arjun Mehta",
    "Elena": "Elena Rostova",
    "Marcus": "Marcus Chen",
    "Sofia": "Sofia Alvarez",
}

_NORMALISED_LOOKUP: dict[str, str] = {
    " ".join(variant.split()).casefold(): canonical
    for variant, canonical in ALIASES.items()
}


def normalise(name: str) -> str:
    """Normalise whitespace and map known entity aliases to canonical names."""
    if not isinstance(name, str):
        raise TypeError(f"Entity name must be a str, got {type(name).__name__}")

    cleaned = " ".join(name.split())
    if not cleaned:
        return ""

    return _NORMALISED_LOOKUP.get(cleaned.casefold(), cleaned)
