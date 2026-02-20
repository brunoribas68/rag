#!/bin/bash
set -euo pipefail

awslocal s3 mb s3://d7-knowledge || true

if [ -d /seed-data ]; then
  awslocal s3 sync /seed-data s3://d7-knowledge/data
fi
