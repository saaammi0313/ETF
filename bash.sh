#!/bin/bash

file=$1

echo "ERROR count:"
grep ERROR "$file" | wc -l

echo "Average latency per symbol:"
awk '
{
  for (i=1; i<=NF; i++) {
    if ($i ~ /^symbol=/) split($i,s,"=")
    if ($i ~ /^latency_ms=/) split($i,l,"=")
  }
  sum[s[2]]+=l[2]
  cnt[s[2]]++
}
END {
  for (k in sum) print k, sum[k]/cnt[k]
}
' "$file"

