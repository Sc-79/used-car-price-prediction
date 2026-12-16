
"use strict";

/* =========================================
   1. CONFIGURATION
========================================= */

// FastAPI backend URL
const API_URL = "http://127.0.0.1:8000/predict";


/* =========================================
   2. GET HTML ELEMENTS
========================================= */

const carForm = document.getElementById("carForm");

const predictButton = document.getElementById("predictButton");

const resultCard = document.getElementById("result");

const predictedPrice = document.getElementById("predictedPrice");

const resultDetails = document.getElementById("resultDetails");

const errorMessage = document.getElementById("errorMessage");


/* =========================================
   3. CHECK HTML ELEMENTS
========================================= */

if (
    !carForm ||
    !predictButton ||
    !resultCard ||
    !predictedPrice ||
    !resultDetails ||
    !errorMessage
) {
    console.error("Required HTML elements were not found.");
}


/* =========================================
   4. GET INPUT VALUES
========================================= */

function getCarData() {

    const carData = {

        brand: document.getElementById("brand").value.trim(),

        year: Number(document.getElementById("year").value),

        km_driven: Number(
            document.getElementById("km_driven").value
        ),

        fuel: document.getElementById("fuel").value,

        seller_type: document.getElementById("seller_type").value,

        transmission: document.getElementById("transmission").value,

        owner: document.getElementById("owner").value,

        mileage: Number(
            document.getElementById("mileage").value
        ),

        engine: Number(
            document.getElementById("engine").value
        ),

        max_power: Number(
            document.getElementById("max_power").value
        ),

        seats: Number(
            document.getElementById("seats").value
        )

    };

    return carData;

}


/* =========================================
   5. VALIDATE INPUT DATA
========================================= */

function validateCarData(data) {

    const currentYear = new Date().getFullYear();

    if (!data.brand) {
        return "Please enter the car brand.";
    }

    if (
        !Number.isInteger(data.year) ||
        data.year < 1900 ||
        data.year > currentYear
    ) {
        return "Please enter a valid manufacturing year.";
    }

    if (
        !Number.isFinite(data.km_driven) ||
        data.km_driven < 0
    ) {
        return "Please enter valid kilometers driven.";
    }

    if (!data.fuel) {
        return "Please select a fuel type.";
    }

    if (!data.seller_type) {
        return "Please select a seller type.";
    }

    if (!data.transmission) {
        return "Please select transmission.";
    }

    if (!data.owner) {
        return "Please select previous owner.";
    }

    if (
        !Number.isFinite(data.mileage) ||
        data.mileage <= 0
    ) {
        return "Please enter valid mileage.";
    }

    if (
        !Number.isFinite(data.engine) ||
        data.engine <= 0
    ) {
        return "Please enter valid engine capacity.";
    }

    if (
        !Number.isFinite(data.max_power) ||
        data.max_power < 0
    ) {
        return "Please enter valid maximum power.";
    }

    if (
        !Number.isInteger(data.seats) ||
        data.seats < 1 ||
        data.seats > 20
    ) {
        return "Please enter a valid number of seats.";
    }

    return null;

}


/* =========================================
   6. SHOW ERROR MESSAGE
========================================= */

function showError(message) {

    errorMessage.textContent = message;

    errorMessage.hidden = false;

    resultCard.hidden = true;

}


/* =========================================
   7. HIDE OLD RESULTS
========================================= */

function clearMessages() {

    errorMessage.textContent = "";

    errorMessage.hidden = true;

    resultCard.hidden = true;

}


/* =========================================
   8. LOADING BUTTON
========================================= */

function setLoading(isLoading) {

    predictButton.disabled = isLoading;

    if (isLoading) {

        predictButton.innerHTML = `
            <span>⏳ Predicting Your Car Price...</span>
        `;

    } else {

        predictButton.innerHTML = `
            <span>✨ Predict Car Price</span>
            <span>→</span>
        `;

    }

}


/* =========================================
   9. FORMAT PRICE
========================================= */

function formatPrice(price) {

    return new Intl.NumberFormat("en-IN", {

        style: "currency",

        currency: "INR",

        maximumFractionDigits: 2

    }).format(price);

}


/* =========================================
   10. DISPLAY PREDICTION RESULT
========================================= */

function displayResult(data) {

    if (
        data.success !== true ||
        !Number.isFinite(Number(data.predicted_price)) ||
        !Number.isFinite(Number(data.car_age)) ||
        typeof data.brand !== "string"
    ) {
        throw new Error("Invalid prediction response from server.");
    }

    const price = Number(data.predicted_price);

    predictedPrice.textContent = formatPrice(price);

    resultDetails.textContent =
        `${data.brand} • ${data.car_age} years old`;

    resultCard.hidden = false;

    resultCard.scrollIntoView({

        behavior: "smooth",

        block: "center"

    });

}


/* =========================================
   11. CALL FASTAPI BACKEND
========================================= */

async function predictCarPrice(carData) {

    const response = await fetch(API_URL, {

        method: "POST",

        headers: {

            "Content-Type": "application/json"

        },

        body: JSON.stringify(carData)

    });


    // Read server response
    const data = await response.json();


    // Check HTTP errors
    if (!response.ok) {

        const detail = data.detail;

        const message = Array.isArray(detail)
            ? detail.map(item => item.msg || "Invalid input").join(", ")
            : typeof detail === "string"
                ? detail
                : "Prediction failed. Please check your input.";

        throw new Error(message);

    }


    return data;

}


/* =========================================
   12. FORM SUBMISSION
========================================= */

carForm.addEventListener("submit", async function (event) {

    // Stop default form submission
    event.preventDefault();


    // Clear previous messages
    clearMessages();


    // Get all form values
    const carData = getCarData();


    // Validate values
    const validationError = validateCarData(carData);


    if (validationError) {

        showError(validationError);

        return;

    }


    try {

        // Start loading
        setLoading(true);


        // Send request to FastAPI
        const result = await predictCarPrice(carData);


        // Display result
        displayResult(result);


    } catch (error) {

        console.error("Prediction Error:", error);


        // Show error to user
        showError(
            error.message || "Something went wrong. Please try again."
        );


    } finally {

        // Stop loading
        setLoading(false);

    }

});


/* =========================================
   13. INITIALIZE APPLICATION
========================================= */

console.log("AutoPrice AI Frontend Loaded Successfully.");

