#!/bin/bash
#Terminal need unar cli.
echo "########################################"
echo "Daehyeon AI DATAHUB file extractor"
echo "########################################"


echo "Finding File Type of '.part*' files..."
echo "\n"

#Find type
FILE_TYPE="*.zip.part*"

#Save Directories Path
PATH_ARR=$(find . -name "$FILE_TYPE" -type f -exec dirname {} + | sort -u)

for ENTRY in $PATH_ARR; do
    echo "FOUND PATH: [$ENTRY]"
done

echo "\n"
echo "Finished Found zip.part* type of files."

ORIGIN_PATH=$(PWD)
PATH_ARR_SIZE=${#PATH_ARR[@]}
CURRENT_PATH_IDX=0

for ENTRY in $PATH_ARR; do
    cd $ENTRY
    echo "CURRENT PATH ${PWD}"

    cat $FILE_TYPE > data.tgz
    mkdir data
    unar -D "data.tgz" -o "./data"
    rm -f data.tgz
    rm -rf $FILE_TYPE
    # rm -rf data
    cd $ORIGIN_PATH
    echo "Fin"
done 


