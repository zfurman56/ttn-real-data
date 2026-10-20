#!/bin/bash
# Run stuteach_post.sh for each "RUN TWIN TEACHER" line of the file $1, one after another.
cd /home/ubuntu/work/ttn-real-data
while read R TW T; do report3/stuteach_post.sh $R $TW $T; done < $1
