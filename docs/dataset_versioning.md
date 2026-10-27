The original BTS dataset contains data that can be considered on further options

For ease of use the entire dataset was not fully downloaded from the source

Only information available before the scheduled departure of a flight may be used for prediction...


### RAW versions
v1 - flights from 1/22 to 6/22 inclusive
Fields:
    DAY_OF_WEEK
    FL_DATE
    OP_UNIQUE_CARRIER
    ORIGIN
    ORIGIN_CITY_NAME
    DEST
    DEST_CITY_NAME
    CRS_DEP_TIME
    DEP_DELAY_GROUP
    CRS_ARR_TIME
    ARR_DELAY_GROUP
    CANCELLED
    DIVERTED
    DISTANCE


### Preprocessed versions
v1 - flights from 1/22 to 6/22 inclusive
Fields:
    DAY_OF_WEEK
    FL_DATE
    OP_UNIQUE_CARRIER
    ORIGIN
    ORIGIN_CITY_NAME
    DEST
    DEST_CITY_NAME
    CRS_DEP_TIME
    DEP_DELAY_GROUP
    CRS_ARR_TIME
    CANCELLED
    DIVERTED
    DISTANCE
    ARR_DELAY_CLASS

ARR_DELAY_CLASS -> based on ARR_DELAY_GROUP, converted the different groups in the ones required by the project

v2 
- EARLY flights in the ARR_DELAY_CLASS are also considered ON_TIME
- Dropped columns CANCELLED and DIVERTED
