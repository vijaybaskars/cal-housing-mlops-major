# Cal Housing MLOPS Major Assignment

Implementation of a complete ML-OPS pipeline for predicting house prices for California Housing Dataset using linear regression with 8bit quantization, testing and container deployment.

## Setup Instructions

1. Clone the repository
2. Create conda environment: `conda create -n cal-housing-major-env python=3.12 pip`
3. Activate environment: `conda activate cal-housing-major-env` 
4. Install dependencies: `pip install -r requirements.txt`
5. Run: pytest tests/test_train.py -v
5. Run: python src/train.py
6. Run: python src/quantize.py
7. Run: python src/predict.py

## Quantization Performance Table

 Metric                   Original Model       Quantized Model      Difference          
-----------------------------------------------------------------
R-Squared Score           0.575788             0.575403             -0.000384           
RMSE                      0.745581             0.745919             +0.000338           
Model Size (KB)           0.403                0.378                -0.025     

## Improvement Summary(With minmal loss in accuracy, achieved good model size reductions)
R-squared loss: 0.067%
RMSE change: +0.045%
Size reduction: 6.3%