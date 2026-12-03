import cv2



def draw_prediction(frame, prediction):
    for single_pred in prediction:
        x1, y1, x2, y2, conf, label = single_pred

        point_1 = (int(x1), int(y1))
        point_2 = (int(x2), int(y2))

        cv2.rectangle(frame, point_1, point_2, (0, 255, 0), 2)

    return frame 