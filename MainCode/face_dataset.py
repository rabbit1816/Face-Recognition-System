import cv2 as cv
import os

def dataset(name):

    os.chdir(r'C:\Users\Windows_11\Desktop\Face-Recognition-System-master\Face-Recognition-System-master\Dataset')

    if not os.path.exists(name):
        os.mkdir(name)
        with open('name_list.txt', 'a') as fp:
            fp.write(name+"\n")

    camera = cv.VideoCapture(0)
    
    count = 0

    while count<100:
        status, frame = camera.read()

        if not status:
            print("Frame is not been captured..Exiting...")
            break
        cv.imshow("Video Window",frame)

        cv.imwrite(r'C:\Users\Windows_11\Desktop\Face-Recognition-System-master\Face-Recognition-System-master/Dataset/'+name+'/img'+str(count)+'.png',frame)

        count=count+1
        if cv.waitKey(1) == ord('q'):
            break

    camera.release()
    cv.destroyAllWindows()